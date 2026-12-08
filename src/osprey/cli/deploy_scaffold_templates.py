"""Templates and render contexts for the ``osprey scaffold`` verbs.

Scaffolding emits generated files into a deployment repo — a CI pipeline, a
post-deploy health check, a systemd unit and its boot hook — and every one of
them is a Jinja template under ``osprey/templates/deploy/``. This module owns
three things the verbs need and nothing else: which template a platform
selects, what context each template expects, and how to turn a profile into
that context.

The split matters because the templates are held to a byte-for-byte golden
(``tests/deployment/goldens/``). Layout decisions — column alignment, comment
wording, divider widths — belong to the templates; the facts a facility supplies
belong here, where they can be derived once and tested directly.

Nearly every input is a profile fact. Deployment coordinates come from the
``deploy:`` block via
:func:`osprey.cli.build_profile_deploy.parse_deploy_block`; everything else is
read from the profile proper. The exceptions are the handful of values a
profile cannot know — the repo's directory name, and, for the systemd unit, the
two absolute paths that describe the machine the unit will run on — and each
one is passed in at emission time rather than guessed at here.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any

from jinja2 import Environment, FileSystemLoader, StrictUndefined

import osprey
from osprey.deployment.build_cache import CACHE_FROM_ENV, CACHE_TO_ENV, KEY_PLACEHOLDER
from osprey.deployment.deployment_record import (
    COMPOSE_PROJECT_KEY,
    DEPLOYMENT_RECORD_RELPATH,
    RUNTIME_KEY,
)
from osprey.deployment.engine_image import (
    ENGINE_IMAGE_CONTEXT,
    ENGINE_RECORD_FILE,
    FORCE_ENGINE_BUILD_ENV,
)
from osprey.deployment.web_terminals.env_production import USERS_ENV_FILENAME
from osprey.deployment.web_terminals.ports import resolve_nginx_port
from osprey.docs_links import DEPLOY_DOCS_URL
from osprey.port_layout import PORT_BASE_CONFIG_KEY, default_port, resolve_port_base
from osprey.repo_layout import child, child_display_path, entry
from osprey.utils.shell_resolver import resolve_shell_command
from osprey.version import pins_prerelease
from osprey_connectors.errors import BuildProfileError

from .build_profile_deploy import DeployConfig
from .build_profile_emit import effective_web_terminals
from .build_profile_resolve import PROFILE_FILENAME
from .profile_conventions import BUILD_OUTPUT_DIR, STATE_DIR

#: Directory holding the shipped deploy templates.
TEMPLATE_DIR: Path = Path(osprey.__file__).parent / "templates" / "deploy"

#: CI platform -> pipeline template. A plain dict rather than a registration
#: API: the set of platforms with a shipped pipeline is closed, small, and
#: already enumerated by ``build_profile_deploy.SUPPORTED_CI_PLATFORMS`` — a
#: second way to add one would just be a second place to forget.
CI_TEMPLATES: dict[str, str] = {"gitlab": "gitlab-ci.yml.j2"}

#: The post-deploy health check, emitted for every platform.
VERIFY_TEMPLATE: str = "verify.sh.j2"

#: The systemd unit that brings a deployment up at boot.
SYSTEMD_TEMPLATE: str = "osprey.service.j2"

#: The no-root fallback for a host whose home is a late mount. A lingering user
#: manager resolves its unit search path once, at boot, before an NFS or autofs
#: home is there — and never looks again, so the unit reads ``not-found`` until
#: someone reloads by hand. The supported fix is a ``RequiresMountsFor``
#: drop-in on ``user@<uid>.service``, which needs root; this script is what an
#: operator without root ends up writing instead, so it is shipped rather than
#: left to be rediscovered.
BOOT_HOOK_TEMPLATE: str = "osprey-boot-hook.sh.j2"

#: Provenance markers the emitted files carry. A file whose first lines name one
#: of these was written by the scaffolder and may be re-emitted; anything else is
#: treated as hand-written.
CI_MARKER: str = "deploy/gitlab-ci"
VERIFY_MARKER: str = "deploy/verify"
SYSTEMD_MARKER: str = "deploy/systemd"
BOOT_HOOK_MARKER: str = "deploy/boot-hook"

#: Where the emitted unit is written, relative to the repo root, and what it is
#: called. Two values because they answer two questions: the unit's header
#: tells the operator which FILE to copy (the row's path, wherever it sits in
#: the repo) and which NAME to pass ``systemctl`` (the file's own name, which is
#: all systemd knows it by once it is copied into the user unit directory).
#: Fixed rather than chosen at emission time: a name the caller could change is
#: a name that header could get wrong.
SYSTEMD_UNIT_PATH: str = entry("osprey.service").path
SYSTEMD_UNIT_NAME: str = PurePosixPath(SYSTEMD_UNIT_PATH).name

#: What the emitted boot hook is called, fixed for the same reason the unit's
#: name is: the script's own header tells the operator the ``@reboot`` line to
#: paste into their crontab, and a name the caller could change is a name that
#: line could get wrong.
BOOT_HOOK_OUTPUT_NAME: str = child("scripts", "boot-hook").path

#: How long systemd may wait for ``osprey up -d``. A oneshot gets 90 seconds by
#: default, which a start that pulls images first will exceed — and a start
#: timeout kills the deploy halfway through. Fifteen minutes is long enough for
#: a cold pull on a slow link and still short enough to end a genuinely wedged
#: start rather than hang the boot on it.
SYSTEMD_START_TIMEOUT_SEC: int = 900

#: How long the crontab job waits for the hook to become readable — in practice
#: how long the home may take to arrive — and, separately, how long the hook
#: then waits for the deployment and the user manager. On a normal boot the
#: automounter followed cron by under twenty seconds; the boot that matters is
#: the messy one, a site power event with the filer coming up after the compute
#: host, where the home can be minutes late and giving up recreates the silent
#: dead stack the hook exists to prevent. Ten minutes of a sleeping shell costs
#: nothing; a hook that waits past that holds a cron slot open on a host nobody
#: is watching.
BOOT_HOOK_TOTAL_WAIT_SEC: int = 600

#: Seconds between the hook's attempts. Short enough that a mount landing two
#: seconds after boot does not cost the deployment a visible delay, long enough
#: that the wait is not a spin.
BOOT_HOOK_POLL_SEC: int = 5

#: Where the boot hook and the crontab job that launches it record their
#: progress: under ``/tmp``, on the local disk, because on the host this exists
#: for the home is the thing that has not arrived yet. Written before any wait,
#: so a boot that never mounted the home still shows whether cron fired the job
#: at all — the one question a mail that never came cannot answer. ``$(id -u)``
#: is expanded by the shell that runs the line, so the same spelling serves the
#: crontab and the script.
#:
#: A directory rather than a bare file, because ``/tmp`` is world-writable and
#: the name is predictable: appending to a file there follows a symlink any
#: local user could have planted, turning the log into an append to a file of
#: their choosing, as the deploying account. Both writers create the directory
#: with mode 700 and use it only if it is a real directory they own — otherwise
#: they log to ``/dev/null`` — and ``/tmp``'s sticky bit keeps anyone else from
#: swapping it out afterwards.
BOOT_HOOK_LOG_DIR: str = "/tmp/osprey-boot-hook.$(id -u)"
BOOT_HOOK_LOG: str = f"{BOOT_HOOK_LOG_DIR}/boot.log"

#: The CI-only variable holding the deploy host's SSH private key. Fixed rather
#: than profile-named: it authenticates the pipeline to the host and is never
#: part of the deployment's own environment, so the profile has no business
#: declaring it under ``env.required``.
DEPLOY_SSH_KEY_VAR: str = "DEPLOY_SSH_KEY"

#: Repo-relative paths the emitted files refer to each other and the repo by.
#: The deployment repo IS the profile root, so every one of these is a bare
#: repo-root path — there is no ``profile/`` prefix and no ``build/<name>/``
#: sibling to key off, which is what lets the pipeline and a laptop run the
#: same commands with no flags.
#: ``VERIFY_PATH`` is the single spelling of the health check's destination —
#: the engine derives its output path from it, and ``test_scaffold_ci`` asks
#: every reader (engine, rendered pipeline, init, post-up hook) about the file
#: that was actually written, so the spellings cannot drift apart in silence.
#: ``BOOT_HOOK_PATH`` is the same idea one directory over: the hook's header
#: prints the ``@reboot`` crontab line an operator pastes, and that line is this
#: path under the repo root, so the spelling the script shows and the spelling
#: the emitter writes to have to be one constant.
PROFILE_PATH: str = PROFILE_FILENAME
BUILD_DIR: str = BUILD_OUTPUT_DIR
STATE_DIR_PATH: str = STATE_DIR
VERIFY_PATH: str = child_display_path("scripts", "verify-script")
#: The one group every health check has: the deployment's containers. It runs
#: first, because a container that is down explains the endpoint failures below it.
CONTAINERS_GROUP_ID: str = "containers"
BOOT_HOOK_PATH: str = child_display_path("scripts", "boot-hook")
#: The facility's own CI file the pipeline includes, and the directory whose
#: ``<name>/Dockerfile`` subdirectories get an image-build job. Read from the
#: rows, like every other path above, so the pipeline names the files where
#: the repo actually keeps them.
CI_EXTRA_PATH: str = entry("ci-extra.yml").path
SERVICES_DIR_PATH: str = entry("services").path

#: What ``osprey users env --output`` writes on the deploy host, at the repo
#: root where compose reads it. Aliased from the writer's own constant rather
#: than spelled again: the pipeline renders this file one line before ``osprey
#: up`` reads it, so a second spelling here would let the pipeline write a name
#: the deploy does not look for — and the deploy would then run on whatever
#: stale file the previous pipeline left behind.
USERS_ENV_NAME: str = USERS_ENV_FILENAME

#: Probes run on the deploy host itself, so every target is loopback regardless
#: of how the outside world reaches the service.
PROBE_HOST: str = "localhost"

#: Where a per-user web terminal answers a probe. Not ``/``: the application
#: asks every caller for a credential, and the deploy host's probe has none, so
#: ``/`` would report a perfectly healthy terminal as down. This route is the
#: one the app's auth gate lets through unauthenticated, for exactly this kind
#: of liveness question.
TERMINAL_LIVENESS_PATH: str = "/health"

# --- the engine image of a deployment that declares engine packages --------------

#: The docker client a declaring pipeline's render job installs onto the images'
#: own Python, on the major line of ``ci_dind``'s daemon: the static release from
#: download.docker.com, for the runner's ``uname -m``.
DOCKER_CLI_VERSION: str = "29.1.3"

#: The buildx plugin installed beside that client. The engine image build reads
#: and writes a registry layer cache, which only BuildKit does.
BUILDX_VERSION: str = "0.30.1"

#: The virtual accelerator's build context name, which is also the cache key its
#: image builds read and write (:mod:`osprey.deployment.build_cache`).
VA_CONTEXT: str = ENGINE_IMAGE_CONTEXT.name

#: The rendered VA build context the images job builds, an artifact of the render
#: job.
VA_RENDERED_CONTEXT: str = f"{BUILD_DIR}/services/{VA_CONTEXT}"

#: The rendered VA compose fragment, whose ``build.args`` are the identity's.
VA_RENDERED_COMPOSE: str = f"{VA_RENDERED_CONTEXT}/docker-compose.yml"

#: The VA's compose service in that fragment.
VA_COMPOSE_SERVICE: str = VA_CONTEXT.replace("_", "-")

#: The render's engine image record; its ``image`` is the tag the images job pushes.
ENGINE_RECORD_PATH: str = f"{BUILD_DIR}/{ENGINE_RECORD_FILE}"

#: The registry repository holding the engine image's layer cache, one tag per
#: cache key.
ENGINE_CACHE_REPO: str = "$REGISTRY/osprey-build-cache"

#: The switch that has a host build its images rather than use prebuilt ones.
PREBUILT_IMAGES_ENV: str = "OSPREY_PREBUILT_IMAGES"

#: The images job that builds and pushes the engine image.
ENGINE_IMAGE_JOB: str = f"image:{VA_CONTEXT}"


@dataclass(frozen=True)
class Probe:
    """One health check in the emitted ``verify.sh``.

    Attributes:
        kind: ``http`` for an endpoint that answers a GET, ``tcp`` for a
            listener that speaks something else.
        label: Text inside the quotes, ``<service>: <what> on <port>``.
        port: Host port the probe targets. Also the sort key within a group.
        path: URL path, for ``http`` probes.
        comment: Lines emitted above the probe, explaining a non-obvious choice.
    """

    kind: str
    label: str
    port: int
    path: str = "/"
    comment: tuple[str, ...] = ()

    @property
    def url(self) -> str:
        """The URL an ``http`` probe fetches."""
        return f"http://{PROBE_HOST}:{self.port}{self.path}"

    @property
    def target(self) -> str:
        """The probe helper's arguments after the label."""
        return self.url if self.kind == "http" else f"{PROBE_HOST} {self.port}"


@dataclass(frozen=True)
class ProbeGroup:
    """A selectable section of ``verify.sh``.

    Attributes:
        id: Name the operator passes as an argument to run only this group.
        divider: Section title in the source's own comment divider.
        heading: Title printed when the group runs.
        comment: Lines emitted under the divider.
        probes: The group's probes, ordered by port.
    """

    id: str
    divider: str
    heading: str
    probes: tuple[Probe, ...]
    comment: tuple[str, ...] = ()


@dataclass
class CIContext:
    """Everything ``gitlab-ci.yml.j2`` renders from.

    Attributes:
        facility_name: The profile's ``name:`` — the pipeline's title.
        osprey_version: Installed framework version, for the provenance header.
        requirement: pip requirement pinning the floor the profile declares.
        registry_url: Full image-name prefix, or ``None`` when no registry is
            configured and none is needed.
        registry_host: The half ``docker login`` takes.
        registry_token_var: Variable naming the registry credential.
        base_registry: The registry standing in for docker.io the pipeline's
            upstream images come from, empty when the profile declares none.
            Deliberately separate from ``registry_url``: that names where this
            deployment's images live, not where upstream ones are mirrored.
        deploy_host: Address the pipeline SSHes to.
        deploy_user: SSH user owning the checkout.
        deploy_path: The checkout's absolute path on that host.
        service_images: Profile-owned services that get an image-build job.
        external_projects: Other projects' images this deployment also pulls.
        environment_url: The address browsers open this deployment at, or
            ``None`` when it has no web tier to link to. The forge shows it as
            the environment's link, so it is derived from the one origin
            authority rather than assembled here (see
            :func:`_environment_url`).
        image_platform: The platform ``images.platform`` states, which the
            facility-owned service images are built for; ``None`` builds them
            for the runner's own.
        declares_engines: Whether the machine tree declares engine packages
            (``simulation/engines.yaml``). ``osprey build`` then runs the
            declared engines inside the virtual accelerator's image, so the
            render job gets a docker daemon and builds that image, and in
            registry mode the images stage pushes it.
        engine_submodules: Whether the declaring render job checks out
            submodules: the profile names a ``machine:`` root, which lives in
            the project directory as a submodule.
        runs_verify_on_up: Whether ``osprey up`` runs the health check itself.
            True only with the web tier enabled — the post-up hook that runs
            ``ops/scripts/verify.sh`` sits on the deploy's web-terminal branch, so
            a backend-only deployment gets no health report unless one is run.
            The pipeline says which of the two it is, and ships no verify job
            either way.
    """

    facility_name: str
    osprey_version: str
    requirement: str
    registry_url: str | None
    registry_host: str | None
    registry_token_var: str | None
    deploy_host: str
    deploy_user: str
    deploy_path: str
    base_registry: str = ""
    service_images: list[str] = field(default_factory=list)
    external_projects: list[dict[str, str]] = field(default_factory=list)
    environment_url: str | None = None
    runs_verify_on_up: bool = False
    image_platform: str | None = None
    declares_engines: bool = False
    engine_submodules: bool = False

    def upstream_image(self, name: str) -> str:
        """The upstream image catalogue's entry *name*, as the pipeline pulls it."""
        from osprey.deployment.upstream_images import upstream_image

        return upstream_image(name, self.base_registry)

    @property
    def has_images_stage(self) -> bool:
        """Whether anything is built or pulled between validate and deploy."""
        return bool(self.registry_url) and bool(
            self.service_images or self.external_projects or self.declares_engines
        )

    @property
    def pushes_engine_image(self) -> bool:
        """Whether the images stage builds and pushes the engine image."""
        return bool(self.registry_url) and self.declares_engines

    @property
    def requirement_pins_prerelease(self) -> bool:
        """Whether the declared floor names a pre-release.

        ``osprey-connectors`` releases on its own tags and OSPREY declares
        only a floor on it, and pip admits a pre-release for the requirement
        that names one but not for that requirement's own dependencies — so
        an install driven by a pre-release floor admits them for the whole
        resolve, which lets it take the newest connectors pre-release. An
        exclusion (``!=``) names a version without pinning one and does not
        count, which is why this asks
        :func:`osprey.version.pins_prerelease` rather than reading the
        specifier here.

        Derived from :attr:`requirement` rather than stored beside it: a
        stored flag is one that can disagree with the requirement it
        describes.
        """
        return pins_prerelease(self.requirement)


@dataclass
class VerifyContext:
    """Everything ``verify.sh.j2`` renders from.

    Attributes:
        facility_name: The profile's ``name:`` — the script's title.
        osprey_version: Installed framework version, for the provenance header.
        groups: The endpoint probe groups, in the order they run after the
            containers group.
        runs_verify_on_up: Whether ``osprey up`` runs this script itself — see
            :attr:`CIContext.runs_verify_on_up`. The header tells the operator
            which it is, so nobody assumes a health report that never runs.
    """

    facility_name: str
    osprey_version: str
    groups: list[ProbeGroup] = field(default_factory=list)
    runs_verify_on_up: bool = False

    @property
    def group_ids(self) -> tuple[str, ...]:
        """Every group the script accepts, in the order it runs them."""
        return (CONTAINERS_GROUP_ID, *(group.id for group in self.groups))

    @property
    def usage_group(self) -> str:
        """The group the usage comment shows as an example argument.

        The containers group leads every script, so the example always names a
        group that exists.
        """
        return self.group_ids[0]

    @property
    def has_tcp_probe(self) -> bool:
        """Whether any group needs the TCP helper.

        A script with no TCP probe must not carry the helper: an unused
        helper is dead text an operator has to read past.
        """
        return any(probe.kind == "tcp" for group in self.groups for probe in group.probes)


@dataclass(frozen=True)
class SystemdContext:
    """Everything ``osprey.service.j2`` renders from.

    Frozen, and every field a plain string: a unit file is read by systemd on a
    host the scaffolder may never see, so nothing here may be recomputed from
    the local machine after the caller has decided what it says.

    Attributes:
        facility_name: The profile's ``name:`` — the unit's ``Description``.
        osprey_version: Installed framework version, for the provenance header.
        repo_root: Absolute path of the deployment repo on the deploy host, and
            the unit's ``WorkingDirectory``. Every ``osprey`` verb finds the
            deployment by walking up from where it runs, and systemd starts a
            unit in no particular directory.
        osprey_bin: Absolute path to the ``osprey`` executable on that host. A
            unit inherits a stripped ``PATH``, so a bare command name is not
            reliably resolvable at boot.
        timeout_start_sec: Seconds systemd allows ``osprey up -d`` — see
            :data:`SYSTEMD_START_TIMEOUT_SEC`.
    """

    facility_name: str
    osprey_version: str
    repo_root: str
    osprey_bin: str
    timeout_start_sec: int = SYSTEMD_START_TIMEOUT_SEC


@dataclass(frozen=True)
class BootHookContext:
    """Everything ``osprey-boot-hook.sh.j2`` renders from.

    Frozen, and every field a plain string or integer, for the same reason
    :class:`SystemdContext` is: the script runs at boot on a host the
    scaffolder may never see, so nothing here may be recomputed from the local
    machine after the caller has decided what it says.

    Attributes:
        facility_name: The profile's ``name:`` — the script's title. One host
            can carry a hook per deployment, and cron mails their output to the
            same account.
        osprey_version: Installed framework version, for the provenance header.
        repo_root: Absolute path of the deployment repo on the deploy host. The
            hook waits for it, because on the host this exists for it sits under
            the same late mount as the home; it is also what makes the
            ``@reboot`` line in the header absolute.
        osprey_bin: Absolute path to the ``osprey`` executable on that host. The
            hook waits for this too: a pip install under the home directory is
            just as absent as the repo until the mount lands, and a unit started
            without it fails where nobody is looking.
        home: Absolute path of the account's home on that host, written into
            the script rather than read from ``$HOME`` at boot: the crontab
            that launches it sets ``HOME=/`` (see
            :func:`boot_hook_crontab_lines`), and asking the identity stack
            with ``getent`` at that moment depends on a service that may have
            started seconds earlier, or not yet.
        crontab_lines: Every line the header tells the operator to paste, from
            :func:`boot_hook_crontab_lines` — one spelling for the header and
            the console.
        poll_seconds: Seconds between attempts — see :data:`BOOT_HOOK_POLL_SEC`.
        total_wait_seconds: Seconds the hook waits in total before giving up and
            saying which piece never arrived — see
            :data:`BOOT_HOOK_TOTAL_WAIT_SEC`.
    """

    facility_name: str
    osprey_version: str
    repo_root: str
    osprey_bin: str
    home: str
    crontab_lines: tuple[str, ...]
    poll_seconds: int = BOOT_HOOK_POLL_SEC
    total_wait_seconds: int = BOOT_HOOK_TOTAL_WAIT_SEC


def boot_hook_crontab_lines(hook: str) -> tuple[str, ...]:
    """The crontab lines that run the boot hook at every boot.

    All of them are needed, and the job is deliberately not a bare
    ``@reboot <hook>``. Two things happen before a cron job's command runs,
    and on a host whose home is a late mount each one kills the job silently:
    cron changes into the crontab's ``HOME`` first, and dies if that directory
    is not there yet; then ``sh`` has to read the script, which sits on the
    same mount. ``HOME=/`` gives cron a directory that exists at boot.
    ``SHELL=/bin/sh`` makes the job's shell a property of these lines rather
    than of whatever an existing crontab set above them — the job is POSIX
    ``sh`` and would not parse under a ``csh``. The job itself lives in the
    crontab — on the local disk — and does the waiting the script cannot do
    for itself: it writes a launch marker to :data:`BOOT_HOOK_LOG` before
    anything else, waits up to :data:`BOOT_HOOK_TOTAL_WAIT_SEC` for the script
    to become readable, and only then runs it. The script restores the real
    ``HOME`` as its first act. Giving up is said on stdout as well as in the
    log: cron mails what a job prints, and this is the one branch where that
    mail is the whole point.

    The log directory is created and checked the way :data:`BOOT_HOOK_LOG`
    describes, in the job as well as in the script: the job writes first.

    No ``%`` anywhere: cron reads it as a newline.

    Args:
        hook: Absolute path of the emitted boot hook on the deploy host.

    Returns:
        The lines in the order they go into the crontab: the two preamble
        assignments, then the ``@reboot`` job.
    """
    attempts = BOOT_HOOK_TOTAL_WAIT_SEC // BOOT_HOOK_POLL_SEC
    job = (
        f'@reboot d={BOOT_HOOK_LOG_DIR}; mkdir -m 700 "$d" 2>/dev/null; '
        f'if [ -d "$d" ] && [ ! -L "$d" ] && [ -O "$d" ]; then log={BOOT_HOOK_LOG}; '
        f"else log=/dev/null; fi; "
        f'echo "$(date) osprey-boot-hook: cron fired" >> "$log"; '
        f"n=0; until [ -x {hook} ] || [ $n -ge {attempts} ]; "
        f"do sleep {BOOT_HOOK_POLL_SEC}; n=$((n+1)); done; "
        f"if [ -x {hook} ]; then exec {hook}; fi; "
        f'echo "$(date) osprey-boot-hook: gave up, {hook} never appeared" | tee -a "$log"'
    )
    return ("SHELL=/bin/sh", "HOME=/", job)


def render(
    template_name: str,
    context: CIContext | VerifyContext | SystemdContext | BootHookContext,
) -> str:
    """Render one deploy template.

    Args:
        template_name: File name under :data:`TEMPLATE_DIR`.
        context: The matching context dataclass.

    Returns:
        The rendered file, ready to write verbatim.
    """
    env = Environment(
        loader=FileSystemLoader(str(TEMPLATE_DIR)),
        keep_trailing_newline=True,
        trim_blocks=True,
        lstrip_blocks=True,
        undefined=StrictUndefined,
    )
    return env.get_template(template_name).render(
        ctx=context,
        ssh_key_var=DEPLOY_SSH_KEY_VAR,
        profile_path=PROFILE_PATH,
        build_dir=BUILD_DIR,
        state_dir=STATE_DIR_PATH,
        verify_path=VERIFY_PATH,
        boot_hook_path=BOOT_HOOK_PATH,
        boot_hook_log=BOOT_HOOK_LOG,
        boot_hook_log_dir=BOOT_HOOK_LOG_DIR,
        users_env_name=USERS_ENV_NAME,
        unit_name=SYSTEMD_UNIT_NAME,
        unit_path=SYSTEMD_UNIT_PATH,
        ci_extra_path=CI_EXTRA_PATH,
        services_dir=SERVICES_DIR_PATH,
        docs_url=DEPLOY_DOCS_URL,
        deployment_record=DEPLOYMENT_RECORD_RELPATH.as_posix(),
        record_runtime_key=RUNTIME_KEY,
        record_project_key=COMPOSE_PROJECT_KEY,
        docker_cli_version=DOCKER_CLI_VERSION,
        buildx_version=BUILDX_VERSION,
        va_context=VA_CONTEXT,
        va_rendered_context=VA_RENDERED_CONTEXT,
        va_rendered_compose=VA_RENDERED_COMPOSE,
        va_compose_service=VA_COMPOSE_SERVICE,
        engine_record=ENGINE_RECORD_PATH,
        engine_cache_repo=ENGINE_CACHE_REPO,
        engine_image_job=ENGINE_IMAGE_JOB,
        prebuilt_images_env=PREBUILT_IMAGES_ENV,
        force_engine_build_env=FORCE_ENGINE_BUILD_ENV,
        cache_from_env=CACHE_FROM_ENV,
        cache_to_env=CACHE_TO_ENV,
        cache_key=KEY_PLACEHOLDER,
    )


def build_ci_context(
    profile: dict[str, Any],
    deploy: DeployConfig,
    profile_dir: Path,
    repo_name: str,
    osprey_version: str | None = None,
) -> CIContext:
    """Derive the CI pipeline's context from a profile.

    Args:
        profile: The resolved raw profile dict.
        deploy: The parsed ``deploy:`` block.
        profile_dir: The deployment repo's root — the directory holding
            ``profile.yml``, and where ``services/`` is looked for.
        repo_name: The deployment repo's directory name, which is the
            deployment's name. Used only as the pipeline title's fallback for a
            profile that names itself nothing; no emitted path keys off it, so
            two checkouts of one deployment at two paths render the same
            pipeline.
        osprey_version: Version for the provenance header; defaults to the
            installed framework's.

    Returns:
        The context :data:`CI_TEMPLATES` renders against.
    """
    from .build_profile_load import config_image_platform

    registry_url = deploy.registry.url if deploy.registry else None
    declares_engines, engine_submodules = _engine_declaration(profile, profile_dir)
    return CIContext(
        facility_name=str(profile.get("name", repo_name)),
        osprey_version=osprey_version or osprey.__version__,
        requirement=_pip_requirement(profile.get("requires_osprey_version")),
        registry_url=registry_url,
        registry_host=registry_url.split("/", 1)[0] if registry_url else None,
        registry_token_var=deploy.registry.token_env_var if deploy.registry else None,
        deploy_host=deploy.host.fqdn or deploy.host.name,
        deploy_user=deploy.host.user,
        deploy_path=deploy.host.project_path,
        base_registry=_profile_base_registry(_config_block(profile)),
        service_images=service_image_names(profile, profile_dir),
        external_projects=[
            {
                "name": project.name,
                "url": project.url,
                "image": project.image,
                "token_env_var": project.token_env_var or "",
            }
            for project in deploy.external_projects
        ],
        environment_url=_environment_url(profile),
        runs_verify_on_up=_web_terminals(profile) is not None,
        image_platform=config_image_platform(profile.get("config")),
        declares_engines=declares_engines,
        engine_submodules=engine_submodules,
    )


def _engine_declaration(profile: dict[str, Any], profile_dir: Path) -> tuple[bool, bool]:
    """Whether the deployment declares engine packages, and names its machine root.

    The machine root is the one :meth:`BuildProfile.resolved_facility_roots`
    resolves: ``machine:`` when the profile names one, else the deployment's own
    facility tree. Only the declaration file's presence is read here; ``osprey
    validate`` in the pipeline checks what it says.

    Args:
        profile: The resolved raw profile dict.
        profile_dir: The deployment repo's root.

    Returns:
        ``(declares_engines, engine_submodules)`` — the second true only for a
        declaring deployment whose profile names ``machine:``.

    Raises:
        BuildProfileError: A declaring machine root lies outside the deployment
            repo. The render job's docker daemon sees the project directory and
            nothing else, so the engine calls could not reach it.
    """
    from osprey_facility.engine_packages import DECLARATION_FILE

    raw_machine = profile.get("machine")
    machine = raw_machine if isinstance(raw_machine, str) and raw_machine.strip() else None
    named = machine is not None
    root = (
        profile_dir / machine
        if machine is not None
        else profile_dir.joinpath(*entry("facility").path.split("/"))
    )
    if not (root / DECLARATION_FILE).is_file():
        return False, False
    if named and not root.resolve().is_relative_to(profile_dir.resolve()):
        raise BuildProfileError(
            f"`machine: {machine}` declares engine packages ({DECLARATION_FILE}) from "
            "outside the deployment repo, where the pipeline's docker daemon cannot "
            "reach it. Keep the machine repository inside the deployment repo (a "
            "submodule) and point `machine:` at it there."
        )
    return True, named


def _environment_url(profile: dict[str, Any]) -> str | None:
    """The address browsers open this deployment at, or ``None``.

    The forge renders this as the environment's link, so it is the same
    browser-facing address the landing page carries and every terminal checks a
    write against — which the deployment already derives once
    (:func:`osprey.deployment.web_terminals.render._external_origin`). Deriving
    it a second time here is what produced ``https://$DEPLOY_HOST``: the SSH
    coordinate under an asserted scheme, with the published port dropped.

    A profile's ``config:`` overlay is a flat bag of dotted keys rather than a
    rendered config, so it is re-wrapped into the shape the resolver takes —
    the same re-wrap the landing-page probe does.

    Args:
        profile: The resolved raw profile dict.

    Returns:
        The origin, or ``None`` when this deployment has no web tier, names no
        ``deploy.fqdn`` and declares no ``external_origin`` — there is then no
        address to link to, and the pipeline emits no ``url:`` at all rather
        than one nothing answers on.
    """
    from osprey.deployment.web_terminals.render import (
        _auth_tls_context,
        _external_origin,
        resolve_nginx_port,
    )

    web = _web_terminals(profile)
    if web is None:
        return None
    profile_config = _config_block(profile)
    root = {
        "deployment": {"port_base": _dotted(profile_config, PORT_BASE_CONFIG_KEY)},
        "modules": {"web_terminals": web},
        "deploy": {"fqdn": _dotted(profile_config, "deploy.fqdn")},
    }
    tls = _auth_tls_context(web)
    try:
        return _external_origin(
            root,
            resolve_nginx_port(root),
            tls_enabled=bool(tls["tls_enabled"]),
            tls_port=int(tls["tls_port"]),
        )
    except ValueError:
        return None


def build_verify_context(
    profile: dict[str, Any],
    osprey_version: str | None = None,
) -> VerifyContext:
    """Derive the post-deploy health check's context from a profile.

    Args:
        profile: The resolved raw profile dict.
        osprey_version: Version for the provenance header; defaults to the
            installed framework's.

    Returns:
        The context :data:`VERIFY_TEMPLATE` renders against.
    """
    groups: list[ProbeGroup] = []

    service_probes = _service_probes(profile)
    if service_probes:
        groups.append(
            ProbeGroup(
                id="services",
                divider="Deployed services",
                heading="Services",
                probes=service_probes,
            )
        )

    web_probes = _web_probes(profile)
    if web_probes:
        groups.append(
            ProbeGroup(
                id="web",
                divider="Web tier",
                heading="Web terminal",
                probes=web_probes,
                comment=(
                    "The landing page is nginx's own file, served before anything asks",
                    "the caller for a credential. A terminal is the application, which",
                    "answers an uncredentialed GET / with a 401 — so it is probed at",
                    f"{TERMINAL_LIVENESS_PATH}, the route its auth gate lets through.",
                ),
            )
        )

    dispatch_probes = _dispatch_probes(profile)
    if dispatch_probes:
        groups.append(
            ProbeGroup(
                id="dispatch",
                divider="Event dispatch",
                heading="Event dispatch",
                probes=dispatch_probes,
            )
        )

    return VerifyContext(
        facility_name=str(profile.get("name", "OSPREY")),
        osprey_version=osprey_version or osprey.__version__,
        groups=groups,
        runs_verify_on_up=_web_terminals(profile) is not None,
    )


def build_systemd_context(
    profile: dict[str, Any],
    repo_root: Path,
    osprey_bin: str | None = None,
    osprey_version: str | None = None,
) -> SystemdContext:
    """Derive the systemd unit's context from a profile and a machine.

    Args:
        profile: The resolved raw profile dict.
        repo_root: The deployment repo's root. Resolved to an absolute path,
            because a unit is started from no directory in particular; a caller
            emitting a unit for a *different* host passes that host's path,
            which is absolute already and travels through untouched.
        osprey_bin: Absolute path to the ``osprey`` executable on the host that
            will run the unit. Defaults to the one that would answer here,
            resolved through the same helper the web terminal uses for a
            stripped ``PATH``.
        osprey_version: Version for the provenance header; defaults to the
            installed framework's.

    Returns:
        The context :data:`SYSTEMD_TEMPLATE` renders against.

    Raises:
        FileNotFoundError: If no ``osprey_bin`` was given and no ``osprey``
            executable can be found — a unit naming a command that is not
            there would fail at boot, where nobody is watching.
    """
    return SystemdContext(
        facility_name=str(profile.get("name", repo_root.name)),
        osprey_version=osprey_version or osprey.__version__,
        repo_root=str(repo_root.resolve()),
        osprey_bin=osprey_bin or resolve_shell_command("osprey"),
    )


def build_boot_hook_context(
    profile: dict[str, Any],
    repo_root: Path,
    osprey_bin: str | None = None,
    osprey_version: str | None = None,
    home: Path | None = None,
) -> BootHookContext:
    """Derive the boot hook's context from a profile and a machine.

    Takes the same arguments as :func:`build_systemd_context`, and for the same
    reasons: the hook exists to start the unit that function's template
    describes, so the two are emitted from one set of host coordinates or they
    describe two different machines. The home is one more such coordinate.

    Args:
        profile: The resolved raw profile dict.
        repo_root: The deployment repo's root. Resolved to an absolute path — a
            crontab entry is run from the account's home with no context, and
            the hook waits on this path by name; a caller emitting a hook for a
            *different* host passes that host's path, which is absolute already
            and travels through untouched.
        osprey_bin: Absolute path to the ``osprey`` executable on the host that
            will run the unit. Defaults to the one that would answer here,
            resolved through the same helper the web terminal uses for a
            stripped ``PATH``.
        osprey_version: Version for the provenance header; defaults to the
            installed framework's.
        home: The account's home on the host that will run the unit. Defaults
            to this machine's, which is the right answer on the machine the
            verb is meant to be run on.

    Returns:
        The context :data:`BOOT_HOOK_TEMPLATE` renders against.

    Raises:
        FileNotFoundError: If no ``osprey_bin`` was given and no ``osprey``
            executable can be found — a hook waiting for a path that will never
            exist would time out every boot.
        RuntimeError: If no ``home`` was given and this machine cannot resolve
            one (``Path.home()``'s own failure) — a user unit has no account to
            belong to there.
    """
    resolved_root = repo_root.resolve()
    return BootHookContext(
        facility_name=str(profile.get("name", repo_root.name)),
        osprey_version=osprey_version or osprey.__version__,
        repo_root=str(resolved_root),
        osprey_bin=osprey_bin or resolve_shell_command("osprey"),
        home=str(home if home is not None else Path.home()),
        crontab_lines=boot_hook_crontab_lines(str(resolved_root / BOOT_HOOK_PATH)),
    )


def service_image_names(profile: dict[str, Any], profile_dir: Path) -> list[str]:
    """List the profile-owned services that earn an image-build job.

    A service qualifies by being declared under the profile's ``services:``
    block *and* carrying a Dockerfile. The first half is what excludes the
    packaged services: the virtual accelerator's service directory is copied
    into a materialized profile with a Dockerfile of its own, but it is declared
    by the ``virtual_accelerator:`` injector rather than by ``services:``, and
    its image comes from its own upstream.

    Args:
        profile: The resolved raw profile dict.
        profile_dir: Directory holding ``profile.yml``.

    Returns:
        Service names, in declaration order.
    """
    declared = profile.get("services")
    if not isinstance(declared, dict):
        return []
    return [
        name
        for name in declared
        if (profile_dir / entry("services").path / str(name) / "Dockerfile").is_file()
    ]


def _pip_requirement(requires: Any) -> str:
    """Turn ``requires_osprey_version`` into a pip requirement."""
    specifier = str(requires).strip() if isinstance(requires, str) else ""
    return f"osprey-framework{specifier}"


def _service_probes(profile: dict[str, Any]) -> tuple[Probe, ...]:
    """Probe every service the deployment actually runs.

    Ordered by port rather than by declaration: the deployed set is assembled
    from two unrelated places (the virtual-accelerator injector and the
    ``services:`` block), so port order is the only ordering that is stable
    under an edit to either of them — and it reads, top to bottom,
    the way ``docker ps`` does.
    """
    probes: list[Probe] = []

    virtual_accelerator = profile.get("virtual_accelerator")
    if isinstance(virtual_accelerator, dict):
        port = _as_port(virtual_accelerator.get("port"), 5064)
        probes.append(
            Probe(
                kind="tcp",
                label=f"virtual-accelerator: Channel Access on {port}",
                port=port,
            )
        )

    probes.extend(_facility_service_probes(profile))
    return tuple(sorted(probes, key=lambda probe: probe.port))


def _facility_service_probes(profile: dict[str, Any]) -> list[Probe]:
    """Probe the facility's own services, named by what they serve.

    A service that publishes a port an ``mcp_servers:`` entry also names is that
    server's container, so the probe borrows the tools the entry allows for its
    description — and stops at the listener, because MCP endpoints do not answer
    a bare GET.
    """
    declared = profile.get("services")
    if not isinstance(declared, dict):
        return []

    probes: list[Probe] = []
    for name, spec in declared.items():
        port = _as_port((spec or {}).get("config", {}).get("port"), 0)
        if not port:
            continue
        tools = _mcp_tools_on_port(profile, port)
        if tools:
            probes.append(
                Probe(
                    kind="tcp",
                    label=f"{name}: {tools} on {port}",
                    port=port,
                    comment=(
                        "A bare GET to an MCP endpoint is not a request it answers, "
                        "so this stops at",
                        "the listener — the same thing the container's own healthcheck "
                        "settles for.",
                    ),
                )
            )
        else:
            probes.append(Probe(kind="tcp", label=f"{name}: service on {port}", port=port))
    return probes


def _mcp_tools_on_port(profile: dict[str, Any], port: int) -> str:
    """Name the tools an ``mcp_servers:`` entry on ``port`` allows."""
    servers = profile.get("mcp_servers")
    if not isinstance(servers, dict):
        return ""
    for spec in servers.values():
        if not isinstance(spec, dict) or _as_port(spec.get("port"), 0) != port:
            continue
        allow = (spec.get("permissions") or {}).get("allow")
        if isinstance(allow, list) and allow:
            return ", ".join(str(tool).replace("_", " ") for tool in allow)
    return ""


def _web_terminals(profile: dict[str, Any]) -> dict[str, Any] | None:
    """The profile's ``modules.web_terminals`` block, or ``None`` when disabled.

    One reader for the enabled-gate, because two emitted facts depend on it:
    the web probe group, and whether ``osprey up`` runs the health check by
    itself. The runtime gate is
    :func:`osprey.deployment.container_lifecycle._web_terminals_enabled`,
    which reads the folded subtree off the BUILT config.

    Resolved through :func:`effective_web_terminals` rather than by reading
    ``modules.web_terminals`` directly, because a ``config:`` block is a flat
    bag of dotted keys and the bundled tier presets inherit their parent's
    whole subtree (``enabled: true`` and all) while switching the module off
    with a separate, deeper ``modules.web_terminals.enabled: false``. Reading
    the subtree key alone answers "enabled" for a profile the build treats as
    disabled — which would emit probes for terminals that never start, and
    promise a health run that never happens.
    """
    web = effective_web_terminals(_config_block(profile))
    if not web.get("enabled"):
        return None
    return web


def _web_probes(profile: dict[str, Any]) -> tuple[Probe, ...]:
    """Probe the nginx landing page and one terminal per roster user.

    The two halves answer at different paths, and the difference is not
    cosmetic. The landing page is nginx's own file, served before anything
    asks the caller for a credential, so ``/`` is exactly what an operator
    opening the deployment sees. A per-user terminal is the application, and
    the application now refuses an uncredentialed request to ``/`` with a 401;
    a probe pointed there would report every healthy terminal as down. Each
    terminal is probed at its unauthenticated liveness route instead, which
    is the same route its container healthcheck uses and the only one the
    app's auth gate lets through without a credential.
    """
    web = _web_terminals(profile)
    if web is None:
        return ()

    # The landing page's port, resolved the way every other reader of a
    # deployment resolves it: the profile's `nginx_port` when it sets one, else
    # the gateway slot of the block the profile's own `deployment.port_base`
    # names. Re-wrapped into the single rendered-config shape the resolver
    # takes, the same way the dispatcher probe below reaches the base.
    profile_config = _config_block(profile)
    port_base = _profile_port_base(profile_config)
    probes = [
        Probe(
            kind="http",
            label="landing page",
            port=resolve_nginx_port(
                {
                    "deployment": {"port_base": _dotted(profile_config, PORT_BASE_CONFIG_KEY)},
                    "modules": {"web_terminals": web},
                }
            ),
        )
    ]

    # Absent an authored `web_base_port`, user 0's terminal is the first port
    # of the panel family in THIS profile's block — the same base the landing
    # page above was resolved against, so the two never drift apart.
    base = _as_port(web.get("web_base_port"), default_port("web", base=port_base))
    # Every card the deployment runs, shared app cards included, placed the way
    # the render places them. Lenient: a probe list is advisory, and an entry
    # the render would refuse is lint's to report, not this reader's to raise on.
    from osprey.deployment.web_terminals.roster import roster_entries

    probes.extend(
        Probe(
            kind="http",
            label=f"terminal ({entry['name']})",
            port=base + entry["index"],
            path=TERMINAL_LIVENESS_PATH,
        )
        for entry in roster_entries(web, strict=False)
    )

    return tuple(sorted(probes, key=lambda probe: probe.port))


def _dispatch_probes(profile: dict[str, Any]) -> tuple[Probe, ...]:
    """Probe the event dispatcher, for a profile that deploys one.

    The port is the one thing here that has two spellings. ``dispatch:`` is
    where a facility sets it, and the build copies that value into
    ``config.services.event_dispatcher.port``, which is what the compose file
    publishes. A facility that overrode the config key directly wins, because
    that is the value the container actually binds.
    """
    if not isinstance(profile.get("dispatch"), dict):
        return ()

    config = _config_block(profile)
    configured = _dotted(config, "services.event_dispatcher.port")
    if configured is None:
        configured = profile["dispatch"].get("dispatcher_port")

    return (
        Probe(
            kind="http",
            label="dispatcher health",
            port=_as_port(configured, default_port("dispatcher", base=_profile_port_base(config))),
            path="/health",
        ),
    )


def _config_block(profile: dict[str, Any]) -> dict[str, Any]:
    """The profile's ``config:`` overrides, or an empty mapping."""
    config = profile.get("config")
    return config if isinstance(config, dict) else {}


def _profile_base_registry(config: dict[str, Any]) -> str:
    """The registry standing in for docker.io the profile's ``config:`` block names.

    Read from the profile alone, with no environment layer, so the committed
    pipeline is a function of the repository and not of the shell that
    scaffolded it.

    Raises:
        BuildProfileError: If the value is not a scalar an image reference can
            carry.
    """
    from osprey.deployment.compose_generator import _axis_config_value

    key = "images.base_registry"
    try:
        return str(_axis_config_value(key, _dotted(config, key))).strip().rstrip("/")
    except ValueError as exc:
        raise BuildProfileError(str(exc)) from exc


def _dotted(config: dict[str, Any], key: str) -> Any:
    """Read a config override written either dotted or nested.

    ``config:`` entries are dotted keys by convention, but a nested mapping is
    accepted by the loader, so both spellings have to resolve here too.
    """
    if key in config:
        return config[key]
    node: Any = config
    for part in key.split("."):
        if not isinstance(node, dict) or part not in node:
            return None
        node = node[part]
    return node


def _profile_port_base(config: dict[str, Any]) -> int:
    """Return the first port of the block this profile's deployment claims.

    Every default port the scaffold emits is derived from the base the profile
    itself resolved, never from the layout's default base: a deployment that
    moved its block has to be probed inside that block. A profile's ``config:``
    overlay is a flat bag of dotted keys rather than a rendered config, so the
    base is read out of it and re-wrapped into the one shape the resolver
    takes — which is also what makes an out-of-range base refuse on this path
    instead of quietly rendering a probe past port 65535.

    Args:
        config: The profile's ``config:`` overrides, as returned by
            :func:`_config_block`.

    Returns:
        The base named by ``deployment.port_base`` in either spelling, or the
        layout default when the profile names none.

    Raises:
        ValueError: If the profile names a base whose block cannot be bound.
    """
    return resolve_port_base({"deployment": {"port_base": _dotted(config, PORT_BASE_CONFIG_KEY)}})


def _as_port(value: Any, default: int) -> int:
    """Coerce a profile-supplied port, falling back to what the caller derived.

    Args:
        value: Whatever the profile put where a port belongs.
        default: The port to use when the profile supplied nothing usable. For
            a framework service this is the caller's layout lookup at the
            profile's own base, never a literal.

    Returns:
        ``value`` as an int, or ``default`` when it is absent or not a number.
    """
    try:
        return int(value)
    except (TypeError, ValueError):
        return default
