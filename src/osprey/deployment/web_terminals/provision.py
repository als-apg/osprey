"""Host-side provisioning of multi-user web-terminal deployments.

Extracts the web-terminal-only provisioning logic ``osprey up`` runs
before and around the compose invocation for a ``modules.web_terminals``
deploy: per-render local image builds (over the render projects ``osprey
build`` rendered), ``.env.users`` generation for local-mode deploys, ``.env.auth``
credential provisioning and its fail-closed gate when authentication is on,
rootless-podman ``loginctl`` linger, the advisory post-up ``verify.sh`` smoke
check, and the dual-compose (backend-services + web stack) orchestration itself.

``osprey.deployment.container_lifecycle._start_stack`` delegates the whole
web-terminal branch to :func:`deploy_up_web_terminals` here; everything generic
or shared with the plain (non-web) deploy path stays in ``container_lifecycle``.
"""

import fnmatch
import functools
import os
import shutil
import subprocess
from importlib.resources import as_file, files
from pathlib import Path

import yaml

from osprey.cli.output import report_fact, warn_fact
from osprey.cli.phase_reporter import report_group as _report_group
from osprey.cli.phase_reporter import report_step as _report_step
from osprey.deployment.build_cache import AUTH_SIDECAR_KEY, build_cache_args, run_image_build
from osprey.deployment.build_progress import with_plain_build_progress
from osprey.deployment.compose_generator import (
    _stage_dev_wheel_for_context,
    compose_base_cmd,
    compose_provider_env,
    control_target_tree_dir,
    derived_compose_dirs,
    ensure_canopy_screen_set_dirs,
    ensure_control_target_dir,
    ensure_settings_changes_dirs,
    ensure_shared_corpus_dir,
    ensure_spool_dir,
    ensure_state_dir,
    resolve_ariel_mirror_dir,
    resolve_facility_bundle_dir,
    resolve_project_name,
    resolve_repo_root,
)
from osprey.deployment.compose_watch import watched_compose_up
from osprey.deployment.image_pull import run_pulling
from osprey.deployment.runtime_helper import (
    ComposeProvider,
    get_container_image_id,
    get_image_id,
    get_runtime_command,
    runtime_env,
    with_plain_progress,
)
from osprey.deployment.subprocess_capture import run_captured
from osprey.deployment.web_terminals.artifacts import (
    DANGEROUSLY_ALLOW_BASH_KEY,
    BashLaunchTokenConflictError,
    LaunchTokenNameError,
    OpenModeCodePanelError,
    OpenModeEgressError,
    application_shell_conflicts,
    bash_launch_token_offenders,
    check_bash_launch_token_conflict,
    check_open_mode_requirements,
    dangerously_allowed_bash_renders,
    deployment_is_open,
    launch_token_name_problems,
    open_mode_code_panels_by_render,
    open_mode_missing_by_render,
    web_compose_file,
    write_web_terminal_artifacts,
)
from osprey.deployment.web_terminals.auth_credentials import (
    AUTH_ENV_FILENAME,
    AuthCredentialsResult,
    AuthSecretsResult,
    ensure_auth_credentials,
    ensure_auth_session_secrets,
    ensure_terminal_secrets,
    raise_if_env_auth_would_be_interpolated,
)
from osprey.deployment.web_terminals.env_production import (
    ensure_env_production,
    users_env_drift_problem,
    users_env_required_problem,
)
from osprey.deployment.web_terminals.lint import lint_web_terminals
from osprey.deployment.web_terminals.postup_hooks import (
    enable_linger,
    run_verify_script,
    warn_if_web_stack_unreachable,
)
from osprey.deployment.web_terminals.readiness import (
    readiness_targets,
    wait_until_ready,
    web_terminal_ready_timeout,
)
from osprey.deployment.web_terminals.render import (
    AUTH_SERVICE_NAME,
    AUTH_SIDECAR_AUDIT_IDENTITY,
    NGINX_SERVICE_NAME,
    _auth_tls_context,
    resolve_auth_image,
)
from osprey.deployment.web_terminals.render_images import (
    build_render_images,
    verify_renders,
)
from osprey.deployment.web_terminals.roster import (
    effective_image_source,
    entry_is_shared,
    image_tag_problem,
    resolve_cards,
    roster_entries,
)
from osprey.deployment.web_terminals.seeding import seed_user_containers
from osprey.deployment.wheel_build import _staged_dev_artifact_paths
from osprey_connectors.logger import get_logger

logger = get_logger("deployment.lifecycle")


def preflight_web_terminals(config: dict, *, repo_root: Path | str | None = None) -> None:
    """Fail-fast web-terminal preflight, run BEFORE any image build.

    ``_start_stack`` invokes this ahead of its (minutes-long) project-image
    build so the deploy aborts that need no image at all — a roster
    :func:`resolve_cards` refuses (no render catalog or no
    ``default_tier``, in either image source; an unknown reference; a
    render with no ``project``), checked first, a registry-mode ``image_tag``
    that expands to an empty tag or tag part
    (:func:`~osprey.deployment.web_terminals.roster.image_tag_problem`), a
    render that would hold
    ``BLUESKY_LAUNCH_TOKEN`` while its agent may also run a shell
    (:func:`~osprey.deployment.web_terminals.artifacts.check_bash_launch_token_conflict`),
    a missing provider auth secret
    (:func:`ensure_env_production`'s fail-closed gate), a registry-mode
    sidecar with no image name (:func:`_require_auth_sidecar_image`) and
    an auth credential that could not be established
    (:func:`_provision_auth_secrets`) — surface in seconds. Local mode first
    checks that every referenced render has a rendered project (the credential
    sweep reads each rendered render's ``config.yml``), exactly as the main
    provisioning path does, which is why the repo root is passed to both: the
    renders it looks for are the ones ``osprey build`` wrote into that repo's
    ``build/``.

    Terminal-secret provisioning (:func:`_provision_terminal_secrets`) runs
    LAST, and for EVERY deployment whatever ``auth.method`` says — deliberately
    outside the ``none`` early return that governs the auth credentials before
    it. Those secrets are what makes nginx the only way into a terminal at all;
    an unauthenticated multi-user deployment needs that no less than an
    authenticated one, and gets it from nowhere else.

    Auth provisioning runs second-to-last, and in both image-source modes: the
    sidecar's credentials are needed whatever the images come from, but minting
    them for a deploy that :func:`ensure_env_production` is about to abort would
    write (and print) passwords for a stack that never comes up.

    Every step is idempotent, so :func:`deploy_up_web_terminals` re-running
    the same sequence later is a cheap no-op: the render check reads and
    writes nothing, and an existing ``.env.users`` is returned as-is. Auth
    provisioning is idempotent in the same sense — an established hash or secret
    is never rewritten. Assumes the project-root cwd every
    other step of ``osprey up`` already relies on.

    Nothing is returned: whatever this preflight (or an operator's hand-edit)
    did to ``.env.auth`` is picked up by the deploy's own re-render, which
    stamps the file's content digest into the sidecar's service definition
    (see :func:`~osprey.deployment.web_terminals.artifacts.write_web_terminal_artifacts`)
    — compose itself then recreates the sidecar on the definition change, so
    no authorship signal needs to survive from here to the ``up``.

    :param repo_root: The deployment repo the renders and secret files are read
        from. Defaults to the one resolved from ``config`` (see
        :func:`_resolved_repo_root`), for a caller that has none to thread.
    """
    root = _resolved_repo_root(config, repo_root)
    web_terminals = (config.get("modules") or {}).get("web_terminals") or {}
    # First, in both image sources: a roster with no render catalog, no
    # default_tier, an unknown reference or a render with no project is
    # refused before anything below mints a credential.
    resolved_users = resolve_cards(web_terminals, config.get("registry") or {}, strict=True)
    if (problem := image_tag_problem(web_terminals)) is not None:
        raise ValueError(problem)
    if effective_image_source(web_terminals) == "local":
        verify_renders(config, resolved_users, repo_root=root)
    # BEFORE ensure_env_production, for the same reason auth provisioning runs
    # last: a render that would hold BLUESKY_LAUNCH_TOKEN while its shipped
    # settings still leave a shell (`Bash` or `Monitor`) open is a deploy that must not come up, and
    # discovering that after the image build would have already minted (and
    # printed) credentials for it. The render seam and `decommission_user` check
    # again — see check_bash_launch_token_conflict for why all three call sites
    # are load-bearing.
    check_bash_launch_token_conflict(config, root)
    # Immediately after, and ahead of the same steps: an OPEN deployment whose
    # renders can still reach the host network is refused on the same terms —
    # before the image build, and before any credential is minted or printed.
    check_open_mode_requirements(config, root)
    # The one waiver of either refusal is never silent: every `up` that runs
    # under it names the key and who it waved through. It reports rather than
    # gates, so it sits below both gates and above the work they guard --
    # silence is how a dev-box key reaches a machine.
    if waived := dangerously_allowed_bash_renders(config, root):
        logger.warning(
            "%s is set: %s may run a shell (Bash or Monitor) while holding a launch "
            "token, so the chat approval on queue_start is not the only way to arm "
            "a queue. "
            "For a dev box with one trusted operator only -- remove the key "
            "before this deployment arms a live machine.",
            DANGEROUSLY_ALLOW_BASH_KEY,
            ", ".join(sorted(waived)),
        )
    ensure_env_production(config, str(root))
    # BEFORE the mint, deliberately: a registry-mode deploy whose sidecar has
    # no image to pull is already doomed, and minting here first would write (and
    # print, once) a password for a stack that never comes up. Moving this call
    # below _provision_auth_secrets silently loses that property.
    _require_auth_sidecar_image(config)
    _provision_auth_secrets(web_terminals, str(root))
    # OUTSIDE _provision_auth_secrets, which returns early on `auth.method:
    # none` — that early return governs who may log in, and a terminal secret is
    # not a login: it is what makes nginx the only route to a terminal at all.
    # An auth-off multi-user deployment needs it exactly as much.
    #
    # Ordered after the credential mint rather than before it, unlike every
    # other step here. The usual rule — abort before the step that PRINTS a
    # password for a doomed stack — carries less weight for this one: a
    # password printed and then aborted on is still the password its stored
    # hash accepts at the next `osprey up`, whereas hoisting this call would
    # change which refusal an operator meets in every failure the two share
    # (an unwritable repo root fails both).
    _provision_terminal_secrets(web_terminals, str(root))


def render_problem(config: dict, repo_root: Path | str) -> str | None:
    """Whether any referenced render's rendered project would refuse this start.

    :func:`verify_renders` asked as a question. It walks the same set
    :func:`preflight_web_terminals` walks, in the same mode gate, and reports
    what that call would have raised — a render with no render, a partial one,
    or a model its provider cannot serve.

    Pure: every step reads. ``resolve_cards`` parses the catalog,
    ``verify_renders`` stats rendered directories and parses their
    ``config.yml`` (expanding ``${VAR}`` against the repo root's ``.env``), and
    neither writes a file, starts a process, or touches the container runtime.

    Registry-mode deploys answer ``None`` unconditionally — nothing on this
    host renders their render projects, so there is no render to have a problem
    with — with one deliberate exception: an OPEN deployment
    (``auth.method: none``) is asked the question in registry mode too, because
    it is refused without those renders anyway.
    :func:`~osprey.deployment.web_terminals.artifacts.check_open_mode_requirements`
    reads each render's rendered ``.claude/settings.json`` to decide whether an
    agent can reach the deployment's own terminals, and fails closed on an
    artifact it cannot read — so on a pull-only host every open deployment meets
    a refusal whose remedy (restore the deny entries and rebuild) cannot clear
    it. Requiring the render here turns that dead end into the one problem the
    operator can act on, and in the order they can act on it: render first
    (``osprey build``), and the gate then reads what the render produced. Open
    mode is therefore a render-requiring posture in both image-source modes,
    which is the deliberate cost of gating on a shipped artifact.

    :param config: Raw deploy config.
    :param repo_root: The deployment repo whose ``build/`` holds the renders.
    :return: The refusal sentence, or ``None`` when every render is usable.
    """
    web_terminals = (config.get("modules") or {}).get("web_terminals") or {}
    if effective_image_source(web_terminals) != "local" and not deployment_is_open(config):
        return None
    registry_cfg = config.get("registry") or {}
    try:
        resolved_users = resolve_cards(web_terminals, registry_cfg, strict=True)
        verify_renders(config, resolved_users, repo_root=Path(repo_root))
    except ValueError as exc:
        return str(exc)
    return None


#: The lint codes an `osprey up` is REFUSED over — the open-door codes, read off
#: the rendered project the start is about to run.
#:
#: Deliberately not "every lint error". The other lint errors already gate the
#: authoring verbs (`osprey profile validate`, `osprey build`, `osprey scaffold
#: web-terminals lint|render`), and a start refused over, say, a duplicate host
#: port would refuse a stack whose ports the operator has since resolved by
#: hand in the rendered file — the authoring verbs own the config's shape.
#: `up` owns one question the authoring verbs cannot answer for it: is a door
#: about to be opened. These codes are that question.
#:
#: * ``shared_card_privileged`` — a card every roster login may open whose
#:   render can edit this deployment. The exposure itself.
#: * ``render_privileges_unknown`` — a render whose document is unreadable
#:   where the answer would decide something. "Cannot tell" is not "harmless"
#:   on the one path where the answer is about to become a running container.
#: * ``auth_seeded_password`` — a login that still accepts a password the
#:   profile publishes, or its own username, on an origin browsers reach from
#:   somewhere other than this machine.
_UP_BLOCKING_LINT_CODES = frozenset(
    {
        "web_terminals.shared_card_privileged",
        "web_terminals.render_privileges_unknown",
        "web_terminals.auth_seeded_password",
    }
)

#: The privilege findings an `osprey up` SAYS but does not refuse over.
#:
#: * ``privileged_default_tier`` — an authoring mistake, not an open door:
#:   the entries that inherit it are still behind whatever wall the deployment
#:   has. Refusing the start of a running stack over roster shape would stop a
#:   shift to fix a profile.
#: * ``unauthenticated_privileged_deployment`` — the ``auth.method: none``
#:   version of the exposure, which is the shipped default and a legitimate
#:   loopback posture; see
#:   :func:`~osprey.deployment.web_terminals.roster.deployment_wide_privileged_exposure_problems`.
#: * ``render_privileges_unknown`` — the same ``auth.method: none`` posture with
#:   the render's document unreadable, which the belt reports at WARN there
#:   rather than dropping. This code appears in BOTH sets, and the two filters
#:   are what tell them apart: each selects on severity AND code, never on code
#:   alone, so the advisory form of this finding can never refuse a start and
#:   the blocking form can never be printed and walked past.
_UP_ADVISORY_LINT_CODES = frozenset(
    {
        "web_terminals.privileged_default_tier",
        "web_terminals.unauthenticated_privileged_deployment",
        "web_terminals.render_privileges_unknown",
    }
)


def _privilege_lint_halves(config: dict, root: Path) -> tuple[list[str], list[str]]:
    """The blocking and advisory privilege findings, off ONE lint pass.

    The blocking and advisory halves of :func:`web_terminal_preflight_report` are
    two readings of the same
    :func:`~osprey.deployment.web_terminals.lint.lint_web_terminals` run, and the
    deploy path wants both. Running the lint once per reading walked every
    referenced render's rendered ``config.yml`` off disk twice, plus notice-doc
    resolution, for an answer that is identical between the two — on a pass whose
    whole promise is to report in seconds.

    :return: ``(blocking messages, advisory messages)``, each in lint order.
    """
    lint_findings = lint_web_terminals(config, project_root=root)
    blocking = [
        finding.message
        for finding in lint_findings
        if finding.severity == "error" and finding.code in _UP_BLOCKING_LINT_CODES
    ]
    advisories = [
        finding.message
        for finding in lint_findings
        if finding.severity == "warn" and finding.code in _UP_ADVISORY_LINT_CODES
    ]
    return blocking, advisories


def web_terminal_preflight_report(
    config: dict, *, repo_root: Path | str | None = None
) -> tuple[list[tuple[str, str]], list[str]]:
    """Both halves of the web-terminal preflight, off one lint pass.

    The blocking half is every :func:`preflight_web_terminals` refusal that can
    be probed instead: the collectable subset of the fail-fast gate, in the
    gate's own order, so an operator reading the collected report meets the
    findings where the deploy would have hit them. Each entry is a
    ``(problem, remedy)`` pair; these refusals all carry their fix inside their
    own prose, so the remedy half is empty and the enumeration prints one block
    per finding.

    The advisory half is the privilege exposures an ``osprey up`` names without
    refusing, for the same reason the profile-altitude warning printers exist: a
    finding nobody prints is a finding nobody has. Both are real exposures that
    are deliberately not build-failing (see :data:`_UP_ADVISORY_LINT_CODES`), so
    the start says them out loud and proceeds; the printing belongs to the
    caller, which already owns this deploy's output column.

    **Also the deploy path's lint gate**, which nothing else on it was. ``osprey
    scaffold web-terminals lint`` and the ``render`` pre-render gate read the
    rendered altitude; ``osprey up`` read none of it, so a hand-edited
    ``build/config.yml`` — a file no build fingerprint covers, since
    ``profile.yml`` is untouched — could share a privileged tier's card
    (``access: any``) and start containers with the lint screaming into a
    terminal nobody ran. Only the open-door codes block here; see
    :data:`_UP_BLOCKING_LINT_CODES`.

    Deliberately NOT the whole of :func:`preflight_web_terminals`:

    * The registry-mode and absent-chain arms of :func:`ensure_env_production`
      stay behind. Both are refusals about a file that does not exist rather
      than about its contents, and the gate reports them unchanged.
    * :func:`_require_auth_sidecar_image` and :func:`_provision_auth_secrets`
      stay behind because the second of them MINTS — it establishes credentials
      and prints them once. A probe that could write is not a probe, and the
      pair are ordered against each other for exactly that reason.

    Nothing here writes, so calling it costs the deploy only the file reads and
    leaves the gate itself to run afterwards, unchanged and idempotent.

    :param config: Raw deploy config.
    :param repo_root: The deployment repo the renders and secret files are read
        from. Defaults to the one resolved from ``config``, as the gate does.
    :return: ``(blocking, advisory)`` — the ``(problem, remedy)`` pairs that
        refuse the start, and the messages it says and proceeds past.
    """
    root = _resolved_repo_root(config, repo_root)
    findings: list[tuple[str, str]] = []

    web_terminals = (config.get("modules") or {}).get("web_terminals") or {}
    if (problem := image_tag_problem(web_terminals)) is not None:
        findings.append((problem, ""))
    if (problem := render_problem(config, root)) is not None:
        findings.append((problem, ""))
    if name_problems := launch_token_name_problems(config, root):
        findings.append((str(LaunchTokenNameError(name_problems)), ""))
    # Same position as in the gate: ahead of the .env.users question, because a
    # render that may arm hardware from a shell is the more serious of the two
    # and an operator reading top-down should meet it first.
    if offenders := bash_launch_token_offenders(config, root):
        applications = application_shell_conflicts(config, root)
        findings.append(
            (str(BashLaunchTokenConflictError(offenders, applications=applications)), "")
        )
    # Next, in the gate's own order: an open deployment whose renders can reach
    # its terminals is the other refusal an operator must see before being told
    # about anything the deploy merely needs. Reported through the gate's own
    # error, so the report an operator reads BEFORE the refusal names the one
    # entry that is lifted rather than the whole egress set — and says "no
    # render here" where that is the actual problem.
    if open_missing := open_mode_missing_by_render(config, root):
        findings.append((str(OpenModeEgressError(open_missing)), ""))
    if code_panels := open_mode_code_panels_by_render(config, root):
        findings.append((str(OpenModeCodePanelError(code_panels)), ""))
    # The broader of the two .env.users questions, not the generate-path one:
    # it covers the render this deploy would refuse to generate AND the file
    # already on disk that the chain can no longer support. Asking both would
    # report the same missing variable twice whenever the file is absent, since
    # the generate-path probe answers with this one's sentence there.
    if (problem := users_env_required_problem(config, root)) is not None:
        findings.append((problem, ""))
    # The same file's other failure: it exists, but a provider secret in it no
    # longer matches the chain. A file OSPREY rendered is re-rendered by the
    # gate, so only an operator's file is a problem to report here.
    if (problem := users_env_drift_problem(config, root)) is not None:
        findings.append((problem, ""))

    blocking, advisories = _privilege_lint_halves(config, root)
    # Last, because the three above are about artifacts this deploy needs and
    # this one is about who the deploy would serve them to — and because an
    # operator whose renders are missing should fix that before being told what
    # the missing renders would have exposed.
    findings.extend((message, "") for message in blocking)

    return findings, advisories


def _provision_terminal_secrets(web_terminals: dict, repo_root: str) -> None:
    """Mint every roster user's terminal secret, then gate the deploy on it.

    Runs in EVERY auth method, sidecar or not. The per-user secret nginx
    stamps onto a proxied request is what lets a terminal refuse everything that
    did not come through nginx; the auth method decides who may walk through
    the front door, not whether the back ones are open. A deployment with no
    login wall is precisely the one with nothing else in the way.

    The whole roster is provisioned, shared cards included — unlike the auth
    credentials, where a shared card has no password of its own. Every entry
    has a terminal, so every entry has a front door.

    Mint first, then gate, for the reason
    :func:`_provision_auth_secrets` spells out: the question is not "was a
    secret configured?" but "does one exist now?", and only the mint can answer
    it. The gate names the variable rather than the user, because the variable
    is what an operator sets and what the compose file references.

    Because this runs in every auth method, so does the roster gate inside it:
    ``ensure_terminal_secrets`` refuses a name outside ``USERNAME_CHARSET_RE``
    on a deployment without a sidecar as well, where nothing checked it
    before. That is a real tightening — ``Alice`` and ``alice.b`` are refused by
    a deploy that used to accept them — and it is the right one: the name is an
    nginx location key and a URL path segment whatever the auth method. The
    refusal says "web-terminal secrets" rather than "auth credentials"
    (``_validate_usernames``'s ``subject``), so an operator who configured no
    authentication is not sent looking for a feature they never turned on.

    :param web_terminals: The already-unwrapped ``modules.web_terminals`` dict.
    :param repo_root: Directory holding the deploy ``.env``.
    :raises RuntimeError: If a roster user has no usable terminal secret after
        the mint (an unwritable ``.env``), or if the roster cannot be keyed —
        a charset violation, or two usernames colliding onto one secret
        variable, both raised by ``ensure_terminal_secrets``.
    """
    # Every card's container refuses a request without its secret, app cards included.
    usernames = [entry["name"] for entry in roster_entries(web_terminals)]
    result = ensure_terminal_secrets(repo_root, usernames)
    if result.missing:
        raise RuntimeError(
            "Cannot deploy web terminals: no terminal secret could be established for "
            f"{', '.join(result.missing)} in {result.env_path}. Each per-user terminal "
            "refuses every request that does not carry its secret, so those users would "
            "get a terminal nobody — including nginx — can reach. Check that file is "
            "writable, or set the variable(s) there by hand. Refusing to deploy."
        )


def _provision_auth_secrets(web_terminals: dict, repo_root: str) -> None:
    """Establish every auth credential this deployment needs, then gate on it.

    A no-op when ``modules.web_terminals.auth.method`` is ``none`` (the
    default): nothing is read, written or warned about, so an unauthenticated
    deployment behaves byte-for-byte as it did before authentication existed.

    Otherwise, in this order:

    1. **Mint** — :func:`~osprey.deployment.web_terminals.auth_credentials.ensure_auth_credentials`
       for the roster (``password`` mode only: it is the sole method that
       consults a stored hash, and an ``oidc`` deployment must not accumulate
       passwords nobody will ever type), then
       :func:`~osprey.deployment.web_terminals.auth_credentials.ensure_auth_session_secrets`,
       which runs in EVERY method. The latter is not optional in ``oidc`` mode
       for two independent reasons: the sidecar 503s without a cookie-signing
       secret, and the sidecar's compose service declares ``env_file:
       .env.auth`` — ``compose up`` hard-fails when that file does not exist,
       so this call is also what brings the file into being on a fresh root.
       A password the mint has to invent is shown once — but only to a terminal;
       see :func:`_mint_echo` for where it goes otherwise and why.
    2. **Gate** — :func:`_raise_if_auth_provisioning_incomplete`, as a
       post-mint invariant. Deliberately after the mint, never instead of it:
       the question is not "was a credential configured?" but "does one exist
       now?", and only the mint can answer that.

    Nothing wraps the mint in ``try``/``except``: ``ensure_auth_credentials``
    raises (writing nothing) on a roster it cannot key — a charset violation,
    or two usernames colliding onto one credential variable — and that raise IS
    the deploy abort. ``osprey up``'s own lint gate
    (:func:`web_terminal_preflight_report`) is scoped to the open-door codes
    of ``_UP_BLOCKING_LINT_CODES`` and says nothing about credential collisions,
    so swallowing this would silently deploy a stack where one operator's
    password opens another's terminal.

    The method is read through
    :func:`~osprey.deployment.web_terminals.render._auth_tls_context` rather
    than off the raw stanza, so the deploy path and the rendered artifacts can
    never disagree about what ``auth`` means — and an unsupported method raises
    here as well, ahead of the render that would otherwise be the first to
    notice.

    Whether the mint added content is deliberately NOT reported: the deploy's
    re-render digests ``.env.auth`` into the sidecar's service definition, so
    compose itself detects any content change — authored here or hand-edited —
    without an authorship signal.

    :param web_terminals: The already-unwrapped ``modules.web_terminals`` dict.
    :param repo_root: Directory holding ``.env``, ``.env.auth`` and
        ``.gitignore``.
    :raises RuntimeError: If a credential could not be established (see the
        gate), or if the roster cannot be keyed (charset violation or two
        usernames colliding onto one credential variable, both raised by
        ``ensure_auth_credentials``).
    """
    auth_ctx = _auth_tls_context(web_terminals)
    if not auth_ctx["sidecar_active"]:
        # Everything below is the sidecar's: password hashes and the session
        # signing secret it checks. Terminal secrets are minted for every
        # method by _provision_terminal_secrets, not here.
        return
    auth_method = auth_ctx["auth_method"]

    _warn_if_env_auth_not_gitignored(Path(repo_root))

    credentials = None
    if auth_method == "password":
        # Shared entries (`access: any`) are left out on purpose: a shared card
        # holds no password of its own — verify checks the opener's credential
        # — so a hash minted under its name would be one nothing ever checks,
        # and a minted password printed for it would tell the operator the
        # opposite of the truth.
        usernames = [
            entry["name"] for entry in roster_entries(web_terminals) if not entry_is_shared(entry)
        ]
        credentials = ensure_auth_credentials(usernames, repo_root, echo=_mint_echo())
        _report_unshown_mints(credentials)
    session_secrets = ensure_auth_session_secrets(repo_root)
    _raise_if_auth_provisioning_incomplete(auth_method, credentials, session_secrets)
    # After the mint rather than before it, uniquely on this path: on a fresh
    # root .env.auth does not exist until ensure_auth_session_secrets creates
    # it, so there would be nothing to scan. Safe here because the mint is
    # idempotent and appends only `$`-free values — a refusal leaves the file
    # exactly as a re-run would rebuild it, unlike the credential-removing
    # verbs (see the function's own docstring for why they scan up front).
    raise_if_env_auth_would_be_interpolated(repo_root)


def _stdout_is_a_terminal() -> bool:
    """Whether stdout is a terminal a person is watching right now.

    Its own function because it is the whole basis of the decision below, and
    because a test needs one seam to move rather than a captured stream to fake.
    """
    import sys

    try:
        return bool(sys.stdout.isatty())
    except (AttributeError, ValueError):
        # A closed or exotic stream. "Not a terminal" is the safe reading: it
        # withholds a secret rather than printing one somewhere unknown.
        return False


def _mint_echo():
    """The sink :func:`ensure_auth_credentials` shows a minted password through.

    A freshly minted web-terminal password exists in cleartext exactly once, in
    whatever this writes to. On a terminal that is a person reading it, which is
    the whole design: the plaintext is never stored, only its hash.

    When stdout is NOT a terminal it is a file, a pipe, or — the case this
    exists for — a CI job log that is retained and readable by everyone with
    access to the project. So there the sink drops the line on the floor, and
    :func:`_report_unshown_mints` says so afterwards. Nothing is echoed on a
    best-effort basis: a password either goes to a live terminal or nowhere.
    """
    if _stdout_is_a_terminal():
        return print
    return lambda _line: None


def _report_unshown_mints(credentials: AuthCredentialsResult) -> None:
    """Say that passwords were minted but deliberately not shown.

    Deliberately does NOT tell the operator to go read them out of
    ``.env.auth``: that file holds password *hashes*, and the plaintext this
    deploy generated is unrecoverable from the moment it is not printed. The two
    remedies named are the two that exist — rotate to a password of the
    operator's choosing, or supply one up front and re-deploy, which the
    credential path prefers over minting.

    No-op when nothing was minted, and never reached on a terminal, where the
    passwords are shown once as they are generated.
    """
    if not credentials.minted or _stdout_is_a_terminal():
        return
    users = ", ".join(sorted(credentials.minted))
    warn_fact(
        logger,
        f"Minted a login password for web-terminal user(s) {users} and did NOT print it",
        "stdout is not a terminal here, and this output can be retained (a CI job log "
        "is readable by everyone with access to the project); the plaintext is gone, "
        f"and only the hash is stored in {credentials.env_auth_path}",
        "set a password you choose with `osprey users passwd <user>`, or put "
        "OSPREY_AUTH_PW_<USER> in .env before the first deploy and it will be hashed "
        "in instead of a random one being minted (a `password:` on the user's "
        "roster entry does the same with a published one)",
    )


def _raise_if_auth_provisioning_incomplete(
    auth_method: str,
    credentials: AuthCredentialsResult | None,
    secrets: AuthSecretsResult,
) -> None:
    """Fail-closed deploy gate: abort before compose when a credential is missing.

    Both provisioning functions *report* a write failure through their
    ``missing`` tuple rather than raising, so this is the single place the
    deploy actually stops — early enough that no container has been created and
    the operator is left with the stack they already had, rather than one whose
    login nobody can pass. BOTH tuples are checked: skipping either would let an
    unwritable ``.env.auth`` log a complaint and proceed to compose anyway.

    A missing password hash can only arise in ``password`` mode, the only mode
    that provisions one at all — hence the ``None`` credentials result
    elsewhere. A missing signing secret counts in every method: without it the
    sidecar answers every request with 503 and the whole deployment is locked
    out.

    :param auth_method: The parsed ``auth.method`` (a sidecar method — the
        caller returns early otherwise).
    :param credentials: The :func:`ensure_auth_credentials` result, or ``None``
        when the method provisions no password hashes.
    :param secrets: The :func:`ensure_auth_session_secrets` result.
    :raises RuntimeError: If either ``missing`` tuple is non-empty. The message
        names each affected user and variable — never a password or a hash.
    """
    problems: list[str] = []
    if credentials is not None and credentials.missing:
        problems.append(
            "no login password could be established for web-terminal user(s) "
            f"{', '.join(sorted(credentials.missing))}"
        )
    if secrets.missing:
        problems.append(f"no value could be established for {', '.join(sorted(secrets.missing))}")
    if not problems:
        return
    raise RuntimeError(
        f"Cannot deploy with modules.web_terminals.auth.method: {auth_method} — "
        f"{'; '.join(problems)}. {secrets.env_auth_path} could not be written "
        "(check the file's permissions and the project root's, then re-run). "
        "Aborting before any container is started: bringing the stack up would "
        "leave the affected user(s) unable to log in at all."
    )


def _warn_if_env_auth_not_gitignored(repo_root: Path) -> None:
    """Warn — never block — when ``.gitignore`` does not cover ``.env.auth``.

    Projects scaffolded before authentication existed have a ``.gitignore``
    that lists ``.env`` and ``.env.users`` but not ``.env.auth``, and
    gitignore matches literal names rather than prefixes, so ``.env`` does not
    cover it. The file this preflight is about to write holds password hashes
    and the sidecar's signing secrets; committing it would publish them.

    Coverage is decided by the LAST matching pattern, the way git decides it: a
    later ``!.env.auth`` un-ignores what an earlier ``.env*`` covered, and that
    file IS tracked, so it must still warn.

    Warn-only by design: the file is written with mode 0600 either way, the
    credentials are only *at risk* if someone stages them, and refusing to
    deploy over the contents of a file the operator may not even track would
    make the auth feature unusable outside a git checkout for no security gain.

    A project root with no ``.gitignore`` at all is left alone: that is
    ordinarily a directory nobody commits from, and a deploy is not the place
    to press an operator into starting a gitignore they never had.
    """
    gitignore_path = repo_root / ".gitignore"
    if not gitignore_path.is_file():
        return
    try:
        lines = gitignore_path.read_text(encoding="utf-8").splitlines()
    except OSError:
        # Unreadable .gitignore — nothing to say that would be trustworthy.
        return
    # git resolves a path against the LAST pattern that matches it, not the
    # first — so `.env*` followed by `!.env.auth` leaves the file TRACKED. Scan
    # every line and keep the polarity of the last match rather than returning
    # on the first: returning early would go quiet on exactly the arrangement
    # that re-exposes the credentials.
    ignored = False
    for line in lines:
        pattern = line.strip()
        if not pattern or pattern.startswith("#"):
            continue
        negated = pattern.startswith("!")
        if negated:
            pattern = pattern[1:]
        # Match the way git does for a root-anchored plain file: leading and
        # trailing "/" are structural, and a pattern may be a glob, so `.env*`
        # counts as covering the file just as `.env.auth` does.
        if fnmatch.fnmatch(AUTH_ENV_FILENAME, pattern.strip("/")):
            ignored = not negated
    if ignored:
        return
    logger.warning(
        "%s does not ignore %s. That file holds this deployment's web-terminal "
        "password hashes and session-signing secrets. Add a %s line to %s so it "
        "cannot be committed.",
        gitignore_path,
        AUTH_ENV_FILENAME,
        AUTH_ENV_FILENAME,
        gitignore_path.name,
    )


# ---------------------------------------------------------------------------
# Auth sidecar: image production and the shared force-recreate primitive
# ---------------------------------------------------------------------------

#: Build-context directory (relative to the project root) the bundled sidecar
#: Dockerfile is materialized into. Under ``build/`` with every other service's
#: context, so it is regenerable and already gitignored.
AUTH_BUILD_CONTEXT = Path("build") / "services" / "auth_sidecar"

#: Files copied out of the bundled template package to form that context. The
#: ``.osprey-layer-anchor`` is not optional: the Dockerfile COPYs it as the
#: guaranteed sibling that keeps its optional ``*.wh[l]`` and
#: ``*.cr[t]``/``*.pe[m]`` globs matching, and it is the same bytes as every
#: service context's copy, which is what lets this image reuse the deps layer
#: the compose-built services already produced. Two more files can land in the
#: context beside these, neither of them bundled: the ``--dev`` wheel, and the
#: site CA :func:`osprey.deployment.container_lifecycle.site_image_build_args`
#: stages there from ``images.site_ca``.
_AUTH_CONTEXT_FILES = ("Dockerfile", ".dockerignore", ".osprey-layer-anchor")

#: Package-relative location of those bundled files. Resolved through
#: importlib.resources rather than ``Path(__file__)`` so it works from an
#: installed wheel too, matching render.py's convention for the .j2 sources.
#:
#: They live beside the module's other templates rather than under
#: ``templates/services/``: that tree is catalog-bound (every directory there
#: must be a registered, project-copied build artifact — see
#: ``BuildArtifactCatalog``), and the sidecar is a web-terminals stack member,
#: not a service a project declares under ``services:``.
_AUTH_TEMPLATE_PACKAGE_PATH = "templates/modules/web_terminals/auth_sidecar"


def auth_sidecar_local_tag(config: dict) -> str:
    """The image tag a local-mode deploy builds for the sidecar.

    Must equal what ``docker-compose.web.yml.j2`` renders when ``auth.image``
    is unset (``{{ auth_image | default(project_name ~ "-auth:local", true) }}``)
    — a mismatch would leave compose referencing a tag nothing built, failing
    at ``up`` with an opaque "no such image". Keyed on the deployment's compose
    project (:func:`resolve_project_name` of the facility config), like every
    other host-visible name the deployment owns.
    """
    return f"{resolve_project_name(config)}-auth:local"


def _require_auth_sidecar_image(config: dict) -> None:
    """Registry-mode gate: the sidecar's image must have a registry name.

    Registry mode builds nothing locally, and the compose overlay falls back to
    the ``:local`` tag when :func:`resolve_auth_image` names no image — a tag
    that mode never produces. Without this the deploy would reach ``compose
    pull``/``up`` and die on a tag no registry has, with nothing to say which
    key was missing. The sidecar is named under ``registry.url`` like the
    terminal images, so this fires only when neither ``auth.image`` nor
    ``registry.url`` is set. Pushing the image is the facility CI's job, as
    for the terminal images.

    A no-op when no sidecar is rendered at all and in local mode
    (:func:`build_auth_sidecar_image` produces the tag there).

    :raises RuntimeError: Registry mode, sidecar active, and neither
        ``auth.image`` nor ``registry.url`` set.
    """
    web_terminals = (config.get("modules") or {}).get("web_terminals") or {}
    if not _auth_tls_context(web_terminals)["sidecar_active"]:
        return
    if effective_image_source(web_terminals) == "local":
        return
    if resolve_auth_image(web_terminals, config.get("registry"), resolve_project_name(config)):
        return
    raise RuntimeError(
        "The auth sidecar has no image to pull. A registry-mode deploy "
        "(modules.web_terminals.image_source: registry, the default) never builds "
        "it locally and names it <registry.url>/<project>-auth:<image_tag>, but "
        "registry.url is not set. Set registry.url (or pin "
        "modules.web_terminals.auth.image), or set "
        "modules.web_terminals.image_source: local to have `osprey up` build "
        "the sidecar image on this host."
    )


def _materialize_auth_build_context(repo_root: Path, dev_mode: bool) -> tuple[Path, bool]:
    """Write the bundled sidecar Dockerfile into this project's build tree.

    The sidecar has no rendered project of its own (unlike a render) and no
    compose ``build:`` block (unlike a backend service), so its build context is
    materialized here from the template package. Overwritten on every deploy: it
    holds no operator-owned content, only the bundled files plus whatever
    ``--dev`` stages beside them.

    :returns: ``(build-context directory, effective dev mode)`` — the second
        element is True only when ``dev_mode`` was requested AND the wheel
        actually landed, the same fail-closed gating ``setup_build_dir``
        applies to compose-rendered services. The caller keys both the
        ``OSPREY_DEV`` build arg and the deps-layer version pin on it, so a
        --dev run whose wheel staging failed keeps the fail-loud pinned
        install rather than silently building released code.
    """
    context_dir = repo_root / AUTH_BUILD_CONTEXT
    context_dir.mkdir(parents=True, exist_ok=True)
    # The directory outlives the deploy, and the Dockerfile installs every
    # wheel it finds: a wheel left from an earlier --dev run beside this run's
    # one is two versions of one distribution, which pip refuses to resolve.
    for artifact in _staged_dev_artifact_paths(str(context_dir)):
        artifact.unlink()
    template_dir = files("osprey").joinpath(_AUTH_TEMPLATE_PACKAGE_PATH)
    for name in _AUTH_CONTEXT_FILES:
        with as_file(template_dir.joinpath(name)) as source:
            shutil.copyfile(source, context_dir / name)
    # Same wheel-drop convention every service build context uses: under --dev
    # the locally-built wheel lands beside the Dockerfile and its optional COPY
    # glob picks it up. Fail-loud rather than silently deploying the pinned PyPI
    # release under a flag that means "run my local code".
    wheel_staged = _stage_dev_wheel_for_context(str(context_dir), dev_mode)
    return context_dir, bool(dev_mode and wheel_staged)


def build_auth_sidecar_image(
    config: dict,
    dev_mode: bool,
    env: dict[str, str],
    *,
    repo_root: Path | str | None = None,
) -> None:
    """Build the sidecar's ``<project_name>-auth:local`` image.

    The local-mode counterpart of :func:`_require_auth_sidecar_image`, and the
    only producer of that tag: the web compose overlay declares the sidecar with
    an ``image:`` and no ``build:`` block, so nothing else would ever create it.
    Called from :func:`deploy_up_web_terminals`'s local branch, beside
    :func:`build_render_images` and before any compose invocation.

    The tag is deliberately local-only, which is exactly why the web stack's
    ``pull`` runs in registry mode ONLY (see :func:`deploy_up_web_terminals`'s
    MODE BRANCH): ``compose pull`` hard-fails on a tag no registry can serve, so
    a local-mode pull would abort the deploy on this image alone.

    Three no-op cases, each deliberate:

    * no sidecar method — no sidecar service is rendered, so nothing to build;
    * registry mode — the image is pulled under :func:`resolve_auth_image`'s
      name (preflight already required one);
    * ``auth.image`` set in local mode — the deployment pinned an external
      image, and building over that pin would produce a tag nothing references.

    :param config: Raw deploy config.
    :param dev_mode: Whether ``--dev`` was passed — stages a locally-built wheel
        into the build context, exactly like every other service image.
    :param env: Environment for the build subprocess.
    :param repo_root: The deployment repo whose ``build/`` zone the build
        context is materialized in. ``None`` resolves it from ``config``.
    """
    web_terminals = (config.get("modules") or {}).get("web_terminals") or {}
    auth_ctx = _auth_tls_context(web_terminals)
    if not auth_ctx["sidecar_active"]:
        return
    if effective_image_source(web_terminals) != "local":
        return
    if auth_ctx["auth_image"]:
        report_fact(
            logger,
            "Skipping the local auth-sidecar build: modules.web_terminals.auth.image "
            f"pins {auth_ctx['auth_image']}, so the deployment supplies the image.",
        )
        return

    # Resolved once, into a local: the build context is materialized under this
    # root AND the build's output spools under it. Passing the raw parameter on
    # to the capture would anchor the spool on the working directory whenever
    # the caller handed nothing down.
    root = _resolved_repo_root(config, repo_root)
    context_dir, effective_dev = _materialize_auth_build_context(root, dev_mode)

    # Base release under effective dev (cache-stable deps layer; the staged
    # wheel overlays the code), running version otherwise — see
    # `osprey.version.get_image_pin_version` for the full rationale.
    from osprey.version import get_image_pin_version, is_prerelease

    osprey_version = get_image_pin_version(effective_dev)

    tag = auth_sidecar_local_tag(config)
    project_label = resolve_project_name(config)
    cmd = [
        get_runtime_command(config)[0],
        "build",
        "-t",
        tag,
        "-f",
        str(context_dir / "Dockerfile"),
        # OSPREY_PROJECT_NAME is what stamps `com.osprey.project` on the image
        # (the Dockerfile's final metadata-only layer), the same ownership label
        # render images carry — `nuke` verifies it before removing a tag, so an
        # unlabeled image here would be left behind by a full teardown.
        "--build-arg",
        f"OSPREY_PROJECT_NAME={project_label}",
        "--build-arg",
        f"OSPREY_VERSION={osprey_version}",
    ]
    if is_prerelease(osprey_version):
        # A beta framework resolves only beside its beta connectors, which
        # pip admits only under --pre; the recipe reads this arg for that.
        cmd.extend(["--build-arg", "OSPREY_PIP_PRE=1"])
    if effective_dev:
        # Keyed on the EFFECTIVE dev mode (wheel actually staged), not the
        # flag: OSPREY_DEV=1 relaxes the Dockerfile's fail-loud pin, and
        # relaxing it with no wheel to overlay would silently build released
        # code under a flag that means "run my local code".
        cmd.extend(["--build-arg", "OSPREY_DEV=1"])
    # The same site build args the project and render images get, from the
    # same producer: this image reaches the identity provider over TLS, so a
    # site CA it does not carry is a login stack that starts green and fails
    # every discovery fetch. Staged into THIS context, after it is
    # materialized above.
    from osprey.deployment.container_lifecycle import site_image_build_args

    cmd.extend(site_image_build_args(config, context_dir))
    cmd.extend(build_cache_args(cmd[0], AUTH_SIDECAR_KEY))
    with_plain_build_progress(cmd)
    cmd.append(str(context_dir))

    # No "building X:" announcement: the live build region carries the progress
    # while it runs, and the step line below reports the finished image.
    logger.debug("Running command:\n    %s", " ".join(cmd))
    # Function-level import, like `compose_build_step_reporter` below:
    # container_lifecycle imports this module at its own top level, so the
    # favour cannot be returned there.
    from osprey.deployment.container_lifecycle import single_image_build_reporter

    # Watched for the duration of the build and no longer; the step line below
    # is what reports the finished image.
    try:
        with (report := single_image_build_reporter(tag)):
            run_image_build(
                cmd,
                functools.partial(
                    run_captured,
                    env=env,
                    spool_name="build-auth-sidecar",
                    repo_root=root,
                    on_line=report,
                ),
            )
    finally:
        # The staged CA is a copy of the operator's bundle; the build has read
        # it, and the next one stages it again from `images.site_ca`.
        from osprey.deployment.container_lifecycle import clear_staged_site_ca

        clear_staged_site_ca(cmd, context_dir)
    _report_step(f"auth sidecar image {tag}")


def _roster_identities(config: dict) -> list[str]:
    """The roster names this web stack renders a terminal for.

    The shared half of :func:`_audit_identities` and
    :func:`_ensure_control_target_dirs`, which want two different sets over the
    same roster: every terminal records audit AND owns a control-context
    record, while the auth sidecar records audit and owns no control context.
    One resolve behind both is what keeps the two from drifting into different
    rosters — a directory provisioned for a user the render does not emit is an
    empty directory nobody writes, and one missed is a bind source the
    container runtime creates root-owned.

    Resolved with ``strict=False`` for the reason
    :func:`_audit_identities` states: an unresolvable render reference renders
    no service and so needs no directory, and the strict resolve that refuses
    it — with an explanation this function has none of — runs later on the same
    path.

    :param config: The deployment configuration
    :type config: dict
    :return: Roster names, in roster order
    :rtype: list[str]
    """
    web_terminals = (config.get("modules") or {}).get("web_terminals") or {}
    registry_cfg = config.get("registry") or {}
    return [entry["name"] for entry in resolve_cards(web_terminals, registry_cfg, strict=False)]


def _ensure_control_target_dirs(config: dict, repo_root: Path | str) -> None:
    """Provision the control-context tree and one directory per roster user.

    The same act, and the same failure, as the spool loop beside this call: a
    bind source the deploy does not create is created by the container runtime
    instead — root-owned under a rootful daemon — after which the terminal's
    dropped ``osprey`` process writes no record at all, every lane and the
    dispatch worker read nothing where the chip should be, and the deployment
    looks healthy while narrowing silently does not hold.

    Both the path and the mode belong to
    :func:`~osprey.deployment.compose_generator.ensure_control_target_dir`,
    the seam the build path provisions through as well, and the only reader of
    ``agent_data.base_dir`` on this side: the directory this deploy provisions
    and the directory the compose overlay binds have to be the same string on
    every host, and a second spelling here would agree with the first only
    until one of them changed how a configured path is anchored. That seam also
    owns the roster-name check, so a name that is not a username is refused
    once, where the rule lives, rather than at each caller that joins it onto
    the tree as a path segment.

    What belongs to this function is the ROSTER: the auth sidecar records audit
    and owns no control context, so a directory for it would be one nothing
    ever writes, and only a web-terminal deploy knows which names render a
    terminal at all.

    Non-fatal by construction, like every other directory on this path: a
    directory that cannot be provisioned — or a roster name the seam refuses —
    warns and the deploy continues, because the single-user case works
    regardless and the multi-user one fails visibly at the first owned write
    rather than by refusing the whole deploy here.

    :param config: The deployment configuration
    :type config: dict
    :param repo_root: The deployment repo root
    :type repo_root: str | pathlib.Path
    """
    tree = control_target_tree_dir(config, repo_root)
    ensure_control_target_dir(config, repo_root, relative_to=repo_root)
    if not tree.is_dir() or tree.is_symlink():
        # Gated on the root actually being a directory the deploy can provision
        # into, the same gate the build path applies: an identity directory under
        # a root that could not be made cannot be made either, and one warning
        # per roster user buries the single line that names the cause -- which
        # the root call above has already emitted. `is_dir()` alone follows
        # links, so a root that is a planted entry has to be refused here too, or
        # every roster user's directory lands inside whatever it leads to.
        return
    for identity in _roster_identities(config):
        ensure_control_target_dir(config, repo_root, identity, relative_to=repo_root)


def _audit_identities(config: dict) -> list[str]:
    """Every audit identity the web stack renders a bind mount for.

    The roster, plus ``sidecar`` whenever a sidecar service is rendered at all.
    Derived from the same two sources the compose overlay renders those services
    from — :func:`resolve_cards` for the users,
    :func:`~osprey.deployment.web_terminals.render._auth_tls_context` for the
    auth method — so the set of directories this deploy provisions is exactly
    the set of directories the render is about to mount. A directory missing
    from here is a bind source the container runtime creates root-owned; one too
    many is an empty directory nobody writes.

    Resolved with ``strict=False``: an unresolvable render reference renders no
    service and so needs no directory, and the strict resolve that refuses it
    (with an explanation this function has none of) runs later on the same path.

    :param config: The deployment configuration
    :type config: dict
    :return: Audit identities, roster order, sidecar last
    :rtype: list[str]
    """
    web_terminals = (config.get("modules") or {}).get("web_terminals") or {}
    identities = _roster_identities(config)
    if _auth_tls_context(web_terminals)["sidecar_active"]:
        identities.append(AUTH_SIDECAR_AUDIT_IDENTITY)
    return identities


def _resolved_repo_root(config: dict, repo_root: Path | str | None) -> Path:
    """This deployment's repo root, resolving it only if nobody handed one down.

    The mirror of :func:`_resolved_compose_provider`, and for the same reason:
    the deploy verbs already hold the real root — ``down_deployment`` was even
    given it as an argument — while the roster verbs enter from the CLI with
    nothing to thread. Resolving it again from ``config`` is not equivalent to
    being handed it: :func:`~osprey.deployment.compose_generator.resolve_repo_root`
    falls back to the working directory, so a verb run from outside the
    deployment resolves to wherever the operator was standing. That is the
    compose project directory, the directory the merged podman-compose document
    is WRITTEN into, and the anchor of every secret file this module reads.

    :param config: Raw deploy config, for the fallback resolution.
    :param repo_root: The root the caller already holds, or ``None`` to resolve.
    """
    if repo_root is not None:
        return Path(repo_root)
    return Path(resolve_repo_root(config))


def _resolved_compose_provider(config: dict, provider: ComposeProvider | None) -> ComposeProvider:
    """This deployment's compose provider, probing for it only if needed.

    ``None`` means "not resolved yet" everywhere in this module, NOT "use the
    docker shape" — the opposite of what it means to
    :func:`~osprey.deployment.compose_generator.compose_base_cmd`, which is
    handed an answer rather than asking for one. The web path is entered both
    ways: the deploy verbs thread down the provider ``_start_stack`` already
    probed for, while the roster verbs (``passwd``, ``decommission``,
    ``prune``) come straight from the CLI with nothing to thread, and both must
    end up emitting the same shape. The probe is memoized per compose argv
    base, so resolving it again here costs no second host call.

    Function-local import: ``container_lifecycle`` imports this module at its
    top level, so importing it back at module scope would be a cycle. It is
    also the seam the deploy tests patch.

    :param config: Raw deploy config, for the runtime it names.
    :param provider: An already-resolved provider, or ``None`` to probe.
    :raises UnsupportedComposeProviderError: The host's compose provider is not
        one OSPREY can invoke correctly.
    """
    if provider is not None:
        return provider
    from osprey.deployment.container_lifecycle import _compose_provider

    return _compose_provider(config)


def web_stack_compose_cmd(
    config: dict,
    env_file_args: list[str] | None = None,
    *,
    repo_root: Path | str | None = None,
    provider: ComposeProvider | None = None,
    runtime: str | None = None,
) -> list[str]:
    """The web stack's pinned ``<runtime> compose ... -f build/docker-compose.web.yml`` argv.

    One builder for every invocation against the web compose project — the
    deploy path's ``pull``/``up``/recreate, ``deploy_down_web_terminals``, and
    the roster verbs' nginx reload and sidecar recreate — so no caller can fork
    the argv and drift from it. It carries the same pinned base as the services
    stack (:func:`~osprey.deployment.compose_generator.compose_base_cmd`): the
    repo root as project directory, the rendered compose file addressed under
    ``build/``, and the repo-root ``.env``.

    That pin is what makes the file's own relative paths correct. The rendered
    compose file lives in ``build/`` while the secrets it names (``.env.auth``,
    ``.env.users``) live at the repo root, and compose resolves both
    against the project directory rather than against the file's own location —
    so pinning the root is what lets one rendered file reference both zones.

    ARGV IS ONLY HALF THE PIN. The shape that carries no
    ``--project-directory`` takes the project directory from the environment
    instead (:func:`~osprey.deployment.compose_generator.compose_provider_env`),
    which this builder cannot set for its caller. Every caller that runs the
    argv returned here must layer that in, over the same provider — the three
    call sites below do it on the line that runs the argv.

    :param env_file_args: The ``--env-file`` fragment the caller already
        resolved. ``None`` resolves it here through
        ``container_lifecycle._env_file_args``, for the roster verbs that are
        entered straight from the CLI and never had one to thread down — so the
        rule (and its "no .env" warning) keeps a single definition.
    :param repo_root: The deployment repo. Defaults to the one resolved from
        ``config``.
    :param provider: The compose provider this deployment's invocations are
        shaped for. ``None`` probes for it (see
        :func:`_resolved_compose_provider`) rather than assuming the docker
        shape — a roster verb has nothing to thread down and must still emit
        the argv its host parses.
    :param runtime: The runtime to invoke instead of the one ``config``
        decides; a teardown passes the runtime the last start recorded.
    :raises UnsupportedComposeProviderError: The host's compose provider is not
        one OSPREY can invoke correctly.
    """
    root = _resolved_repo_root(config, repo_root)
    provider = _resolved_compose_provider(config, provider)
    if env_file_args is None:
        # Function-local import: container_lifecycle imports this module at its
        # top level, so importing it back at module scope would be a cycle
        # (same reason render_images imports _resolve_pip_spec locally).
        from osprey.deployment.container_lifecycle import _env_file_args

        env_file_args = _env_file_args(root, provider)
    return compose_base_cmd(
        with_plain_progress(
            [runtime, "compose"] if runtime else get_runtime_command(config),
            provider=provider,
        ),
        [web_compose_file(root)],
        root,
        env_file_args,
        provider,
    )


def force_recreate_auth_sidecar(
    config: dict,
    env_file_args: list[str] | None = None,
    *,
    repo_root: Path | str | None = None,
    env: dict[str, str] | None = None,
    provider: ComposeProvider | None = None,
) -> None:
    """Recreate the auth sidecar container so it re-reads ``.env.auth``.

    Compose bakes ``env_file`` CONTENT into a container at creation time, and
    podman-compose never recreates a container whose service definition is
    unchanged — so after ``.env.auth`` changes, neither a plain ``up -d`` nor a
    restart puts the new credentials in force. Only a recreate does. (The
    deploy path needs no call here: it re-renders the compose file, whose
    digest label turns the content change into a service-definition change
    that compose itself acts on — see
    :func:`~osprey.deployment.web_terminals.artifacts.write_web_terminal_artifacts`.)

    One function because its callers — the paths that change ``.env.auth``
    WITHOUT issuing a plain ``up`` the label could act through — must all do
    it identically:

    1. the lifecycle verbs (``decommission_user``/``prune_users``), which purge
       a departed user's entries and must kill that user's sessions at once;
    2. ``osprey users passwd <user>``, so a rotated password takes effect
       immediately rather than at the next full deploy.

    Re-renders the artifacts (via :func:`write_web_terminal_artifacts`) before
    the recreate, so the container it creates carries the digest label of the
    exact ``.env.auth`` it bakes. Without this, every caller above recreates
    from a compose file rendered BEFORE its file mutation, leaving label !=
    sha256(baked env): the next ``osprey up`` re-renders the current digest,
    sees a definition change, and spuriously bounces an already-current sidecar
    — and, worse, a byte-exact revert of ``.env.auth`` to the pre-mutation
    content would render a digest MATCHING the stale label, so podman-compose
    would skip the recreate and silently keep serving the reverted-away
    credentials. The render is best-effort: if it fails, the recreate still
    runs against the existing compose file (a recreate always re-bakes the
    CURRENT file content — only the label lags, at the cost of one spurious
    bounce at the next deploy), because skipping the recreate over a render
    error would leave a purged user's password in force.

    Scoped to the single ``auth`` service: recreating the whole stack would
    bounce every live terminal for a change none of them can see.

    A no-op (with a warning) when the repo has no rendered
    ``build/docker-compose.web.yml`` — there is no stack to recreate, and
    failing here would turn "nothing was deployed yet" into a deploy error.
    One repo answers that probe, the pre-recreate re-render, and the compose
    argv: all three are taken from the ``repo_root`` resolved once at the top
    of this function, so the probe can only ever address the file the recreate
    runs against. Split, they diverge quietly — a probe made against the
    working directory answered "no" for a repo whose stack was rendered and
    running, so ``osprey users passwd`` warned, recreated nothing, and reported
    a rotation that was never put in force.

    :param config: Raw deploy config (selects the runtime and the pinned
        compose project).
    :param env_file_args: The ``["--env-file", ".env"]`` (or ``[]``) argv
        fragment the caller resolved, exactly as the ``up``/``down`` paths take
        it; ``None`` lets :func:`web_stack_compose_cmd` resolve it, which is what
        the lifecycle verbs (``passwd``, ``decommission``, ``prune``) pass since
        they are entered straight from the CLI.
    :param repo_root: The deployment repo this recreate acts on — the one whose
        ``build/`` is probed and re-rendered and whose root compose pins as the
        project directory. Passed by every caller that already resolved a repo
        from its ``config_path`` (the roster verbs in
        :mod:`~osprey.deployment.web_terminals.lifecycle`), which is what lets
        them run from any working directory. ``None`` falls back to
        :func:`~osprey.deployment.compose_generator.resolve_repo_root` on
        ``config`` alone, whose last resort is the working directory — correct
        only for a caller standing in the repo.
    :param env: Base environment for the subprocess; defaults to this process's
        own. Pinned with ``COMPOSE_PROJECT_NAME`` here either way, so the
        recreate addresses the same compose project the stack was brought up in.
    :param provider: The compose provider to shape the invocation for; ``None``
        probes for it, which is what the roster verbs pass.
    """
    root = _resolved_repo_root(config, repo_root)
    compose_file = web_compose_file(root)
    if not compose_file.exists():
        logger.warning(
            "No rendered web stack at %s. Skipping the auth sidecar recreate. "
            "Any %s change takes effect at the next `osprey up`.",
            compose_file,
            AUTH_ENV_FILENAME,
        )
        return
    # Restore the label invariant before recreating: the compose file on disk
    # was rendered BEFORE this caller's .env.auth mutation, so its digest label
    # describes the file's previous content. See the docstring for both
    # consequences; best-effort per the same docstring. Handed the same `root`
    # the probe and the argv use — a re-render into a different repo's build/
    # would leave the file this recreate actually reads carrying the stale
    # label it exists to refresh.
    try:
        write_web_terminal_artifacts(config, root)
    except (ValueError, OSError) as exc:
        logger.warning(
            "Could not re-render the web-terminal artifacts before the auth sidecar "
            "recreate (%s). Recreating against the existing docker-compose.web.yml. "
            "The recreated container still bakes the current %s, but its digest label "
            "lags until the next `osprey up` re-renders (costing one extra "
            "sidecar recreate there).",
            exc,
            AUTH_ENV_FILENAME,
        )
    # Deliberately NOT scanned here, though this is the one line every path
    # that re-bakes .env.auth passes through. A recreate is always the step
    # that puts an ALREADY-APPLIED file change into force, so refusing at this
    # point would leave the file and the running sidecar disagreeing — for
    # `decommission`/`prune`, the file would say a departed user is gone while
    # the sidecar still accepts their password, which is the precise divergence
    # those verbs exist to close. The scan runs ahead of each mutation instead;
    # see auth_credentials.raise_if_env_auth_would_be_interpolated.
    # Resolved once and passed to both halves, below the early return above: a
    # repo with no rendered stack has nothing to recreate, and asking the host
    # what its compose provider is would turn that no-op into a refusal.
    provider = _resolved_compose_provider(config, provider)
    _force_recreate_services(
        web_stack_compose_cmd(config, env_file_args, repo_root=root, provider=provider),
        runtime_env(
            config,
            {
                **(env if env is not None else dict(os.environ)),
                **compose_provider_env(provider, root),
            },
            ignore_orphans=True,
        ),
        [AUTH_SERVICE_NAME],
        repo_root=root,
    )


def _force_recreate_services(
    web_cmd: list[str],
    run_env: dict[str, str],
    services: list[str],
    *,
    repo_root: Path | str | None = None,
) -> None:
    """Run one service-scoped ``up -d --force-recreate`` for ``services``.

    The single place that argv is built. Always service-scoped: a bare
    ``up -d --force-recreate`` would bounce every live terminal in the stack,
    which is exactly what every caller (the post-``up`` reconcile, the deploy
    path's nginx rebind, and :func:`force_recreate_auth_sidecar`) exists to
    avoid.

    :param repo_root: The deployment repo whose ``var/logs/`` holds this
        recreate's spooled output. Both callers already resolved it.
    """
    cmd = web_cmd + ["up", "-d", "--force-recreate", *services]
    logger.debug(f"Running command:\n    {' '.join(cmd)}")
    # Safe to run again: Docker Compose makes every image present before it
    # recreates anything, so an attempt the registry failed left the services
    # as they were; a provider that had recreated one already recreates it
    # once more.
    run_pulling(
        cmd,
        functools.partial(
            run_captured, env=run_env, spool_name="compose-force-recreate", repo_root=repo_root
        ),
    )
    _report_step(f"recreated {', '.join(services)}")


def _services_stack_has_services(config: dict, compose_files: list[str]) -> bool:
    """Whether the backend-services compose files name at least one service.

    A listed service (``deployed_services``) always has a rendered file. A
    derived service (:func:`~osprey.deployment.compose_generator.derived_compose_dirs`)
    is not listed, so it counts when its own ``<dir>/docker-compose.yml`` is
    among *compose_files*. The top-level network-only file names none.

    :param config: Raw deploy config.
    :param compose_files: Compose files ``prepare_compose_files`` resolved.
    :return: ``True`` when ``compose up`` on *compose_files* has a service to start.
    """
    if config.get("deployed_services"):
        return True
    derived = set(derived_compose_dirs(config))
    return any(Path(path).parent.name in derived for path in compose_files)


def deploy_up_web_terminals(
    config: dict,
    compose_files: list[str],
    dev_mode: bool,
    env: dict[str, str],
    env_file_args: list[str],
    provider: ComposeProvider | None = None,
    *,
    repo_root: Path | str | None = None,
) -> None:
    """Reconcile the web-terminal stack (plus any co-deployed backend services).

    Renders and writes the web-terminal artifacts (``docker-compose.web.yml``,
    ``nginx/nginx.conf``, ``nginx/landing.html``) under the project root via
    :func:`write_web_terminal_artifacts`, ensures ``.env.users`` exists
    (:func:`ensure_env_production` — see below), then reconciles TWO
    INDEPENDENT compose invocations rather than merging everything behind one
    ``-f`` list:

    1. The backend-services stack (``compose_files``, possibly just the
       network-only top-level file when no service is rendered — see the
       services guard below), exactly as the plain
       non-web path would run it (``up`` (``--build`` under ``dev_mode``)
       ``-d``, no ``pull``).
    2. The web-terminal stack (``docker-compose.web.yml`` alone): ``up -d``,
       preceded by ``pull`` in registry mode only (see the mode branch
       below).

    MODE BRANCH — ``modules.web_terminals.image_source`` (default
    ``"registry"``), read directly here rather than threaded through as a
    parameter so this function stays the single place that decides the
    mode-dependent step order:

    - **registry** (the default): :func:`ensure_env_production`
      only exists-checks in this mode (raises if ``.env.users`` is
      missing — a registry deploy expects CI to have produced it already),
      then the web stack runs ``pull`` before ``up -d``.
    - **local**: :func:`ensure_env_production` generates ``.env.users``
      from ``.env`` when absent. Then :func:`build_render_images` builds
      every referenced render's ``<project>:local`` image —
      called with :func:`osprey.deployment.web_terminals.roster.resolve_cards`'s
      ``strict=True`` output, so an unresolvable render reference (unknown
      catalog entry, or ``local`` mode with no catalog/``default_tier``
      configured at all) raises HERE, before any compose invocation, rather
      than surfacing as an opaque "no such image" failure at ``compose up``.
      Local mode's web-stack invocation then runs bare ``up -d`` — NO
      ``pull`` anywhere on this path. This is load-bearing, not an
      optimization: ``compose pull`` hard-fails (exit 1) on a local-only
      tag it can't find in any registry, the same trap the backend-services
      sub-invocation below already avoids for a service with no published
      upstream tag.

    WHY TWO INVOCATIONS, NOT ONE ``-f a -f b -f build/docker-compose.web.yml``:
    not path resolution. Compose resolves every *relative* path in
    every merged ``-f`` file (bind-mount sources, ``build:`` contexts,
    ``env_file:``) against ONE directory, and both invocations below pin
    that directory to the same repo root
    (:func:`~osprey.deployment.compose_generator.compose_base_cmd`), with every
    template spelled against it. Two files, one base — which is what makes the
    web file's ``env_file: .env.auth`` (repo root) and its ``./build/nginx/…``
    mounts (render zone) both resolve correctly from a single pin.

    What keeps them apart is the command SEQUENCE, not the paths: the web stack
    runs ``pull`` before ``up`` in registry mode, which the services stack must
    never do (a service with only a ``build:`` block has no upstream tag, and
    ``compose pull`` hard-fails on it), while ``dev_mode`` gives the services
    stack a ``build`` step the web stack has no use for. Merging the two behind
    one ``-f`` list would mean re-expressing that split as per-service argument
    lists; it is possible under the pinned base, and deliberately not done here.
    Splitting costs nothing functionally: the web stack runs every service under
    ``network_mode: host`` (see ``docker-compose.web.yml.j2``), so it never
    needed to join ``osprey-network`` from the services file anyway.

    The services sub-invocation runs whenever ``compose_files`` names a
    service (see :func:`_services_stack_has_services`): a listed service
    (``config["deployed_services"]`` non-empty) or a derived service whose
    compose file the build rendered — agent-record is rendered for every
    deployment, so a web-terminals-only deploy starts it before the terminals.
    Only a stack of nothing but the top-level
    ``build/services/docker-compose.yml`` (a bare network declaration, no
    ``services:`` key) skips it, because ``compose up`` on a file with zero
    services fails outright with ``no service selected``. It also never runs
    ``pull``: unlike the web stack's
    images (always registry-hosted — ``nginx:*-alpine`` and
    ``<registry>/web-terminal:latest``), a deployed service like
    ``event_dispatcher`` may declare only a ``build:`` block with no
    published upstream tag, and ``compose pull`` hard-fails (exit 1) on a
    buildable service compose can't find remotely — ``compose up`` builds it
    locally instead, exactly like the plain non-web path already relies on.

    This path always runs detached, regardless of the caller's ``--detached``
    flag: ``_start_stack``'s non-detached path ``os.execvpe``-replaces the current
    process (see below), which would make it impossible for a caller to run
    anything — e.g. the post-up hook this function ends with — after
    ``compose up`` returns. A web-terminal deploy needs that hook, so it can
    never take the execvpe path.

    Idempotency comes from compose's own reconciliation (``pull`` (registry
    mode only) + ``up -d`` for the web stack; plain ``up -d`` for the
    services stack, mirroring the non-web path): no bespoke digest/state
    diffing, and deliberately no ``--force-recreate`` on either invocation,
    so a no-op second run recreates zero containers. Each invocation is
    preceded by a ``rm -f`` stale-container preflight (see the inline
    comments for why it is service-scoped and why ``--remove-orphans`` is
    forbidden on this path); running containers are untouched, so the
    zero-recreate property holds. Under ``dev_mode`` the
    services ``up -d`` also carries ``--build``, mirroring the non-web
    path's dev-mode ``--build``: without it, a co-deployed backend service's
    cached image tag would keep running the stale code from its first
    build. The web stack never needs ``--build`` — none of its images have
    a ``build:`` block (registry mode) or is otherwise built with this
    module's own dev-wheel machinery (local mode — see
    :func:`build_render_images`).

    :param config: Raw deploy config.
    :param compose_files: Compose files ``prepare_compose_files`` already
        resolved — always at least the top-level network-only file, even for
        a web-terminals-only deploy (see the services guard above for why
        that alone doesn't get an ``up`` invocation).
    :param dev_mode: Whether ``--dev`` was passed; appends ``--build`` to the
        services stack's ``up -d`` invocation when set, and is threaded into
        :func:`build_render_images` (local mode) for its own dev-wheel
        staging.
    :param env: Base environment for the pull/up subprocesses (already has
        ``DEV_MODE`` applied by the caller when relevant); pinned with
        ``COMPOSE_PROJECT_NAME`` via :func:`runtime_env` before use here so
        both invocations share one project namespace — and so the volume
        namespace compose derives matches the project name baked into
        container labels.
    :param env_file_args: The ``["--env-file", ".env"]`` (or ``[]``) argv
        fragment ``_start_stack`` resolved via ``_env_file_args``; passed in
        rather than recomputed here so the "no .env" warning stays defined in
        one place and this module needs no import back into
        ``container_lifecycle``.
    :param provider: The compose provider ``_start_stack`` probed for, threaded
        down so both invocations below carry the shape the ``env_file_args``
        above were already resolved for. ``None`` probes again (memoized) —
        the fragment and the argv it is spliced into must never disagree about
        the provider, which is what a fragment threaded in without its provider
        would produce.
    :param repo_root: The deployment repo ``_start_stack`` resolved, threaded down
        for the same reason the fragment above is: it is the compose project
        directory both invocations are pinned to, and re-resolving it here can
        answer the working directory instead (see :func:`_resolved_repo_root`).
        ``None`` resolves it from ``config``.
    """
    # The deployment repo: the compose project directory both invocations below
    # are pinned to, the root the artifacts are rendered under (into build/),
    # and the anchor for every secret file this path reads.
    repo_root = _resolved_repo_root(config, repo_root)
    provider = _resolved_compose_provider(config, provider)

    # The facility-knowledge bundle every entitled web terminal is about to
    # bind-mount. Provisioned BEFORE the render, not merely before compose:
    #
    # * A missing bind source is created by the container runtime instead, and a
    #   rootful daemon creates it owned by ROOT — after which neither the
    #   operator who authors the bundle nor a non-root container can write it.
    # * The GID strategy is inherit-never-invent on the host side: the directory
    #   is made setgid and group-writable so every writer's files take the
    #   DIRECTORY's group, whichever uid each container runs as. No numeric GID
    #   is chosen here.
    # * Ordering is why this sits above the render rather than below it. setgid
    #   confers group OWNERSHIP, not group MEMBERSHIP, so the containers only
    #   reach the corpus because the render emits `group_add: [<gid>]` — and it
    #   can only read that gid off a directory that already exists. Rendering
    #   first would emit no group at all on a first deploy, and the multi-user
    #   case would silently not work until the next `osprey up`.
    #
    # Non-fatal by construction: a directory that cannot be provisioned warns
    # and deploys anyway, because single-user sharing works regardless.
    bundle_dir = resolve_facility_bundle_dir(config, repo_root)
    if bundle_dir is not None:
        bundle_gid = ensure_shared_corpus_dir(bundle_dir, relative_to=repo_root)
        if bundle_gid is not None:
            # Stated, not left to be discovered: an operator who needs to grant a
            # colleague write access to the corpus has to know which group.
            logger.info(
                f"Facility-knowledge bundle shared via group {bundle_gid} "
                "(every web terminal joins it; the sidecar indexes it read-only)."
            )

    # The ARIEL qmd mirror, for exactly the reasons above: every entitled
    # terminal's own qmd_export module writes into it, the sidecar indexes it
    # read-only, and the render can only emit the group it can read off disk.
    mirror_dir = resolve_ariel_mirror_dir(config, repo_root)
    if mirror_dir is not None:
        mirror_gid = ensure_shared_corpus_dir(mirror_dir, relative_to=repo_root)
        if mirror_gid is not None:
            logger.info(
                f"ARIEL qmd mirror shared via group {mirror_gid} "
                "(every entitled web terminal writes it; the sidecar indexes it read-only)."
            )

    # Every spool and state subdirectory this stack is about to bind: one per
    # roster user, plus the sidecar's fixed one whenever a sidecar is rendered. Provisioned
    # BEFORE the render for the same ordering reason the bundle above is, minus
    # one: no gid is read back here, because the group membership that survives
    # the privilege drop is granted inside the container by the entrypoint,
    # which stats the mounted directory itself. What still has to be true before
    # compose runs is that the directory EXISTS and is group-writable — a bind
    # source the container runtime creates is root-owned, and the dropped
    # `osprey` process then writes nothing while the deployment looks healthy.
    #
    # Resolved non-strictly: an unresolvable roster entry renders no service, so
    # it needs no directory, and refusing here would move the strict resolve's
    # error (raised below, with its own explanation) to a place that cannot
    # explain it.
    for identity in _audit_identities(config):
        ensure_spool_dir(repo_root, identity, relative_to=repo_root)
        ensure_state_dir(repo_root, identity, relative_to=repo_root)

    # The settings-change request store, and each roster login's two
    # directories in it: every terminal binds its own, an admin's binds the
    # sides whole.
    ensure_settings_changes_dirs(repo_root, _roster_identities(config), relative_to=repo_root)

    # The screen sets the profile declares: every terminal that shows the
    # screen viewer binds each one read-only, and podman refuses a bind whose
    # source is missing. The start verbs are as-built, so a directory removed
    # since the build is made again here.
    ensure_canopy_screen_set_dirs(repo_root, config)

    # The control-context tree, and one directory in it per roster user: the
    # other per-identity bind this stack is about to declare, provisioned here
    # for the same reason and at the same point as the spool and state
    # subdirectories above. The build path writes the tree's framework-owned contents (marker,
    # worker and service identities); the roster is this path's to add, because
    # only a web-terminal deploy has one.
    _ensure_control_target_dirs(config, repo_root)

    write_web_terminal_artifacts(config, repo_root)

    web_terminals = (config.get("modules") or {}).get("web_terminals") or {}
    local_mode = effective_image_source(web_terminals) == "local"

    if local_mode:
        # strict=True: an unresolvable render reference is a misconfiguration
        # that must surface HERE -- before compose ever runs -- not as an
        # opaque unbuilt-tag failure at `compose up` (see docstring's MODE
        # BRANCH section). `osprey up`'s lint gate
        # (`web_terminal_preflight_report`) blocks only on the open-door codes
        # of `_UP_BLOCKING_LINT_CODES`, so this strict resolve is still the only
        # preflight standing between a broken render catalog and that opaque failure.
        registry_cfg = config.get("registry") or {}
        resolved_users = resolve_cards(web_terminals, registry_cfg, strict=True)
        # Every referenced render must already have the project `osprey build`
        # rendered for it, so the image build below always finds a complete
        # context. This renders nothing: a gap is a stale or partial build, and
        # the refusal names the rebuild that fixes it.
        verify_renders(config, resolved_users, repo_root=repo_root)
        # ensure_env_production AFTER that check because the check REFUSES: its
        # claude_code credential sweep reads each rendered render's config.yml,
        # so a deploy missing one has to be stopped before the sweep meets a
        # directory that is not there. Still BEFORE any compose invocation: a
        # missing/ungeneratable .env.users would otherwise surface as an
        # opaque compose "env file not found" failure only once `up` runs.
        ensure_env_production(config, repo_root)
        build_render_images(config, resolved_users, dev_mode, env)
        # The sidecar's own local-only tag, produced by the same rule and at the
        # same point as the render images: nothing else builds it, and the web
        # stack's `up` below would otherwise die on a tag that does not exist.
        build_auth_sidecar_image(config, dev_mode, env, repo_root=repo_root)
    else:
        # Registry mode pulls prebuilt images and has no render to check; the
        # same before-compose rule holds.
        ensure_env_production(config, repo_root)

    # One environment for both invocations below: the same project name (which
    # is what makes them one compose project), the same orphan suppression (each
    # is only part of that project's `-f` list), and — for the shape that parses
    # no `--project-directory` — the same project directory, pinned here because
    # argv cannot carry it.
    run_env = runtime_env(
        config,
        {**env, **compose_provider_env(provider, repo_root)},
        ignore_orphans=True,
    )

    # ---- backend services (own compose project directory: build/services/) --
    # Skipped when the files name no service at all -- see docstring for why
    # `up` on the network-only top-level file alone would fail outright.
    if _services_stack_has_services(config, compose_files):
        services_base = compose_base_cmd(
            with_plain_progress(get_runtime_command(config), provider=provider),
            compose_files,
            repo_root,
            env_file_args,
            provider,
        )
        # Stale-container preflight (see _start_stack): clear this stack's own
        # wedged created/exited containers — a created container from an
        # aborted deploy holds its published host ports on Docker Desktop and
        # blocks the next `up`. `rm -f` is service-scoped to THIS invocation's
        # -f files, never touches running containers or volumes, and no-ops
        # (exit 0) on a clean stack. Deliberately NOT `--remove-orphans`
        # anywhere on this path: both invocations share one
        # COMPOSE_PROJECT_NAME, so orphan-removal in either would destroy the
        # OTHER stack's containers as "orphans" of the shared project.
        _report_group("services")
        services_rm = services_base + ["rm", "-f"]
        logger.debug(f"Running command:\n    {' '.join(services_rm)}")
        run_captured(
            services_rm,
            env=run_env,
            spool_name="compose-services-rm",
            repo_root=repo_root,
            check=False,
        )
        _report_step("cleared stale service containers")
        # Function-level import, like `_env_file_args` below: container_lifecycle
        # imports this module at its own top level, so the favour cannot be
        # returned there.
        from osprey.deployment.container_lifecycle import (
            _compose_build_selection,
            _resolve_prebuilt_images,
            compose_build_step_reporter,
        )

        prebuilt = _resolve_prebuilt_images(config)
        selection = _compose_build_selection(compose_files, repo_root, env)
        builds = not prebuilt and (dev_mode or bool(selection.held))
        if dev_mode and prebuilt:
            # Same bargain as the plain path (see _start_stack): the service tags
            # are already on the host, `up --no-build` runs against them, and a
            # missing one surfaces as compose's own "No such image".
            _report_step("skipped image build (prebuilt images)")
        elif builds:
            # Mirrors the plain non-web path's dev-mode build (see _start_stack):
            # without a rebuild, a co-deployed service's cached image tag keeps
            # running the stale code from its first build. Build in its own step,
            # then `up --no-build`, to dodge the `up --build` containerd
            # image-store race. A service an override holds (see _start_stack)
            # makes a non-dev start build here too, naming only the others:
            # compose's implicit build-on-up cannot leave it out.
            for fact in selection.held_facts():
                report_fact(logger, fact)
            build_targets = selection.build_targets()
            if build_targets is not None:
                services_build = services_base + ["build", *build_targets]
                logger.debug(f"Running command:\n    {' '.join(services_build)}")
                # Watched only for as long as the build runs — same scope as the
                # plain path's build (see _start_stack).
                with (report := compose_build_step_reporter()):
                    run_image_build(
                        services_build,
                        functools.partial(
                            run_captured,
                            env=run_env,
                            spool_name="build-services",
                            repo_root=repo_root,
                            on_line=report,
                        ),
                    )
                _report_step("built service images")
        services_cmd = services_base + ["up"]
        if dev_mode or prebuilt or selection.held:
            # Same bargain as the plain path (see _start_stack): non-dev has no
            # build step of its own, so on a prebuilt host compose's implicit
            # build-on-up is the last thing that could build a locally-tagged
            # impostor over an image the mirror never delivered. Wired here as
            # well as on the plain path deliberately — this is the site a
            # web-terminals host actually reaches. A held service ups with
            # `--no-build` too, so compose starts the image the override names.
            services_cmd.append("--no-build")
        services_cmd.append("-d")
        logger.debug(f"Running command:\n    {' '.join(services_cmd)}")
        with watched_compose_up(services_cmd, config=config, env=run_env) as bounds:
            run_pulling(
                services_cmd,
                functools.partial(
                    run_captured,
                    env=run_env,
                    spool_name="compose-services-up",
                    repo_root=repo_root,
                    **bounds,
                ),
                timeout=bounds.get("timeout"),
            )
        _report_step("backend services started")

    # ---- web-terminal stack (same pinned project directory: the repo root) --
    # Built AFTER the services invocations have run, not merely after their argv
    # was built: the podman shape merges its `-f` list into one document at a
    # fixed path (`.osprey-compose.yml`), so this call overwrites the document
    # the services invocations above read. They are finished with it by here.
    web_cmd = web_stack_compose_cmd(config, env_file_args, repo_root=repo_root, provider=provider)

    # Same stale-container preflight as the services stack above (and same
    # no-`--remove-orphans` constraint — see that comment).
    _report_group("web terminals")
    web_rm = web_cmd + ["rm", "-f"]
    logger.debug(f"Running command:\n    {' '.join(web_rm)}")
    run_captured(web_rm, env=run_env, spool_name="compose-web-rm", repo_root=repo_root, check=False)
    _report_step("cleared stale web-terminal containers")

    if not local_mode:
        # Registry mode only: local-only tags have no upstream to pull from,
        # and `compose pull` hard-fails (exit 1) on one -- see docstring's
        # MODE BRANCH section. This is the load-bearing guard the task exists
        # to add; never run `pull` unconditionally here again.
        pull_cmd = web_cmd + ["pull"]
        logger.debug(f"Running command:\n    {' '.join(pull_cmd)}")
        run_pulling(
            pull_cmd,
            functools.partial(
                run_captured, env=run_env, spool_name="compose-web-pull", repo_root=repo_root
            ),
        )
        _report_step("pulled web-terminal images")

    up_cmd = web_cmd + ["up", "-d"]
    logger.debug(f"Running command:\n    {' '.join(up_cmd)}")
    with watched_compose_up(up_cmd, config=config, env=run_env) as bounds:
        run_pulling(
            up_cmd,
            functools.partial(
                run_captured,
                env=run_env,
                spool_name="compose-web-up",
                repo_root=repo_root,
                **bounds,
            ),
            timeout=bounds.get("timeout"),
        )
    _report_step("web-terminal stack started")

    # Post-`up` recreate for podman's same-tag image drift. A changed
    # `.env.auth` needs nothing here: the render above stamped its content
    # digest into the sidecar's service definition, so the `up -d` itself
    # already recreated the sidecar on any content change.
    _reconcile_web_stack_recreates(config, web_cmd, run_env, repo_root=repo_root)

    # Recreate nginx, never merely reload it: the build stage regenerates
    # `build/` from scratch (rmtree + re-render), so a running nginx's FILE
    # bind mounts (nginx.conf, landing.html) still point at the previous
    # render's inodes. Through an orphaned mount `nginx -s reload` re-reads
    # the dead inode (native Linux) or fails outright (Docker Desktop's
    # VirtioFS propagates the unlink, so the landing page 404s and the
    # healthcheck flips unhealthy) — either way the freshly rendered config
    # can never reach the running container. A service-scoped recreate is the
    # one verb that rebinds the mounts. Reload remains correct only where the
    # render rewrites the files IN PLACE (same inode) — the roster verbs, via
    # write_web_terminal_artifacts — and that call site keeps it.
    _force_recreate_services(web_cmd, run_env, [NGINX_SERVICE_NAME], repo_root=repo_root)

    # -----------------------------------------------------------------------
    # POST-UP HOOK — web-terminal reconcile complete (`compose up -d`
    # succeeded, containers running). Linger runs first so a rootless-podman
    # host survives the deploy operator's session ending before seeding's
    # (longer-running, per-user) exec calls are attempted; seeding itself
    # tolerates per-user failures and logs rather than aborting the deploy.
    # verify.sh runs once containers are seeded, so its health probes see the
    # fully-reconciled state -- see run_verify_script for why its result is
    # advisory only and never raises from here. The host-reachability probe
    # runs last and is likewise advisory (see warn_if_web_stack_unreachable:
    # on Docker Desktop a fully-healthy stack can still be unreachable from
    # the host). It gets this invocation's `web_cmd`/`run_env` so it can bounce
    # the stack to re-register a stale Docker Desktop port forward -- the one
    # failure mode `up -d` structurally cannot fix on its own, because the
    # containers' definitions are unchanged and compose reconciles nothing.
    # Between linger and seeding, the readiness gate: `up` reports success only
    # once every service of the stack answers its own healthcheck, and seeding
    # then finds every terminal up rather than skipping the slow ones.
    # -----------------------------------------------------------------------
    enable_linger(config, run_env)
    wait_until_ready(
        get_runtime_command(config)[0],
        readiness_targets(web_compose_file(repo_root), resolve_project_name(config)),
        run_env,
        web_terminal_ready_timeout(config),
    )
    seed_user_containers(config, env=run_env)
    run_verify_script(str(repo_root), run_env)
    warn_if_web_stack_unreachable(config, web_cmd=web_cmd, run_env=run_env)


def _reconcile_web_stack_recreates(
    config: dict,
    web_cmd: list[str],
    run_env: dict[str, str],
    *,
    repo_root: Path | str | None = None,
) -> None:
    """Issue the one post-``up`` force-recreate this deploy needs: image drift.

    **Image drift** (podman only). ``podman-compose`` 1.0.6 treats a
    container as up-to-date whenever its service definition is unchanged, so
    a same-tag digest change (a re-pulled ``:latest``, or any moving tag)
    never triggers a recreate — ``up -d`` leaves the container running the
    previous image. This inspects, for each service the rendered
    ``docker-compose.web.yml`` declares, the image ID its ``image:``
    reference now resolves to versus the image ID its running container was
    created from. Gated to podman: ``docker compose`` already recreates a
    service after its image is re-pulled, so a second forced recreate would
    needlessly bounce a live terminal. Every inspection is advisory — a
    service whose image or container can't be inspected (missing image,
    container not yet created) is skipped, never aborting the deploy.

    A stale ``.env.auth`` is NOT this function's problem: the render
    step digests the file into the auth sidecar's service definition (the
    ``osprey.auth.env.digest`` label), and a definition change is the recreate
    trigger every compose implementation honours — verified on Docker Compose
    v2.34 and podman-compose 1.0.6/1.6.0, whose config hashes both cover
    service labels. Image drift stays here because no label can express "the
    same tag now names different bytes".

    An all-match run issues no compose command at all.

    :param config: Raw deploy config (selects the runtime).
    :param web_cmd: The web stack's ``<runtime> compose -f docker-compose.web.yml
        [--env-file ...]`` base argv, reused verbatim so the recreate runs
        against the same compose project as the preceding ``up``.
    :param run_env: The ``COMPOSE_PROJECT_NAME``-pinned environment shared by
        every web-stack invocation.
    :param repo_root: The deployment repo — the rendered compose file this
        reads and the spooled output of any recreate it issues both hang off
        it. Defaults to the one resolved from ``config``.
    """
    root = Path(repo_root) if repo_root is not None else None
    changed: list[str] = []

    runtime = get_runtime_command(config)[0]
    if runtime == "podman":
        # The rendered compose file (written at the top of
        # deploy_up_web_terminals) is the single source of truth for which
        # services exist and what image / container name each carries -- reading
        # it here keeps this reconcile free of any per-service name
        # reconstruction and covers nginx and every per-user terminal uniformly.
        # Resolved lazily, inside the branch that needs it: the docker path
        # touches neither the compose file nor a recreate.
        root = root if root is not None else resolve_repo_root(config)
        compose_file = web_compose_file(root)
        try:
            compose_doc = yaml.safe_load(compose_file.read_text(encoding="utf-8"))
        except (OSError, yaml.YAMLError) as exc:
            logger.warning(
                "image-drift reconcile skipped: could not read %s: %s", compose_file, exc
            )
            compose_doc = None

        services = (compose_doc or {}).get("services") or {}
        for service_name, service in services.items():
            service = service or {}
            image = service.get("image")
            container = service.get("container_name")
            if not image or not container:
                continue
            tag_id = get_image_id(runtime, image, env=run_env)
            running_id = get_container_image_id(runtime, container, env=run_env)
            if tag_id is None or running_id is None:
                # Missing image or not-yet-created container -- advisory skip.
                continue
            if tag_id != running_id:
                changed.append(service_name)

    if not changed:
        return

    _force_recreate_services(web_cmd, run_env, changed, repo_root=root)


def deploy_down_web_terminals(
    config: dict,
    env: dict[str, str],
    env_file_args: list[str],
    provider: ComposeProvider | None = None,
    *,
    repo_root: Path | str | None = None,
    runtime: str | None = None,
    project: str | None = None,
) -> None:
    """Tear down the web-terminal stack — the mirror of
    :func:`deploy_up_web_terminals`'s second compose invocation.

    ``down_deployment``'s services invocation does not carry the web compose file
    in its ``-f`` list (the two stacks stay separate invocations — see the WHY
    TWO INVOCATIONS note on :func:`deploy_up_web_terminals`), so the web stack
    needs this dedicated ``down``. Without it the web containers outlive every
    ``osprey down`` and keep serving beside a stopped services stack, holding
    their host-global ``container_name``s (``<project>-web-<user>``,
    ``<project>-nginx``) and their host ports.

    A no-op when the repo has no rendered ``build/docker-compose.web.yml``
    (nothing was ever deployed from here, or ``build/`` was wiped).
    Volumes are deliberately kept, mirroring the services
    ``down`` (no ``--volumes``): per-user claude-config/agent-data volumes
    are the durable user state ``osprey users remove`` manages.

    Best-effort: a failing web ``down`` is logged loudly but never raises —
    the caller's services ``down`` (which execvpe-replaces the process) must
    still run, or a broken web stack would leave the backend services
    running too.

    :param config: Raw deploy config, for the repo root, the provider and,
        when ``project`` is not given, the pinned compose project.
    :param env: Base environment to layer the ``COMPOSE_PROJECT_NAME`` pin
        onto, exactly like the ``up`` path's invocations.
    :param env_file_args: ``["--env-file", ".env"]`` (or ``[]``) argv
        fragment, resolved by the caller.
    :param provider: The compose provider the caller probed for; ``None``
        probes again (memoized), so the shape matches the fragment above.
    :param repo_root: The deployment repo being torn down — the one the caller
        resolved the fragment above against. ``None`` resolves it from
        ``config`` (see :func:`_resolved_repo_root`).
    :param runtime: The runtime the last start recorded, invoked instead of
        the one ``config`` decides.
    :param project: The compose project the last start recorded, pinned
        instead of the one ``config`` resolves.
    """
    root = _resolved_repo_root(config, repo_root)
    if not web_compose_file(root).exists():
        return
    # Below the no-stack early return, like force_recreate_auth_sidecar's: a
    # teardown with nothing to tear down must not fail on the host's provider.
    provider = _resolved_compose_provider(config, provider)
    down_cmd = web_stack_compose_cmd(
        config, env_file_args, repo_root=root, provider=provider, runtime=runtime
    )
    down_cmd.append("down")
    logger.debug(f"Running command:\n    {' '.join(down_cmd)}")
    result = subprocess.run(
        down_cmd,
        env=runtime_env(
            config,
            {**env, **compose_provider_env(provider, root)},
            ignore_orphans=True,
            project=project,
        ),
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        logger.warning(
            "web-terminal stack down failed (rc=%s). Its containers may still be running:\n%s",
            result.returncode,
            result.stderr,
        )
