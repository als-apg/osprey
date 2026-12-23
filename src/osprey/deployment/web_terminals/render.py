"""Renders the multi-user web-terminal deployment artifacts from a facility config's
``modules.web_terminals`` stanza.

Three artifacts come out of one facility config: the docker-compose overlay (one
service per user + nginx), the nginx routing fragment, and the static landing page.
All port arithmetic is delegated to :func:`osprey.deployment.web_terminals.ports.allocate_ports`
— this module only builds the per-service context list and hands it to Jinja2.
"""

from __future__ import annotations

import json
import posixpath
import re
import shutil
from collections.abc import Mapping
from dataclasses import dataclass
from importlib.resources import as_file, files
from pathlib import Path, PurePosixPath
from typing import Any, NamedTuple
from urllib.parse import quote

from jinja2 import Environment, FileSystemLoader

from osprey.agent_record import credentials as agent_record_credentials
from osprey.agent_record.config import (
    HISTORY_SERVICE,
    history_app_port,
    history_origin_port,
    history_page_deployed,
    parse_agent_record_block,
)
from osprey.agent_record.identities import (
    BRIDGE_IDENTITIES,
    OPERATOR_IDENTITY,
    reader_entries,
)
from osprey.agent_runner.claude_state import (
    CLAUDE_CONFIG_VOLUME_SUFFIX,
    CLAUDE_PROJECTS_VOLUME_SUFFIX,
)
from osprey.bluesky_bridge_connection import LANE_KEYS, LANE_ONE, lane_env_prefix
from osprey.config_guards import is_positive_int
from osprey.deployment.compose_generator import (
    DISPATCH_WORKER_SERVICE_PREFIX,
    FIXED_SERVICE_AUDIT_IDENTITIES,
    LIVE_SWITCHES_CONTAINER_DIR,
    SETTINGS_CHANGES_CONTAINER_DIR,
    VALUE_SETS_DIR_ENV_VAR,
    WEB_TERMINAL_CHANNEL_SNAPSHOT,
    WRITE_LEDGER_VIEW_CONTAINER_DIR,
    WRITE_REQUESTS_CONTAINER_DIR,
    canopy_screen_set_mounts,
    canopy_value_sets_relpath,
    configured_ariel_mirror_path,
    deployed_app_audit_identities,
    guarded_run_relpath,
    live_switches_relpath,
    repo_identity,
    repo_relative_mount_source,
    resolve_base_registry,
    resolve_project_name,
    resolve_repo_root,
    settings_changes_relpath,
    simulated_target_configured,
    write_ledger_relpath,
    write_requests_relpath,
)
from osprey.deployment.control_identity import (
    CONTROL_IDENTITY_CONTAINER_DIR,
    CONTROL_IDENTITY_CONTAINER_PATH,
)
from osprey.deployment.proxy_env import PROXY_ENV_NAMES
from osprey.deployment.qmd_service import is_loopback_bind
from osprey.deployment.upstream_images import upstream_image
from osprey.deployment.web_terminals.auth_credentials import (
    TERMINAL_SECRET_VAR_PREFIX,
    terminal_secret_var,
)
from osprey.deployment.web_terminals.naming import WEB_SERVICE_PREFIX
from osprey.deployment.web_terminals.ports import (
    PANEL_ENV_VARS,
    allocate_ports,
    base_ports_from_config,
    resolve_nginx_port,
)
from osprey.deployment.web_terminals.roster import (
    REGISTRY_MODE_MISSING_URL,
    SUPPORTED_MCP_TOPOLOGY,
    USERNAME_CHARSET_RE,
    access_wire_value,
    as_dict,
    authored_people,
    configured_registry_url,
    control_identity_problems,
    effective_image_source,
    entry_is_shared,
    expand_tier_principals,
    forwarded_identity_for,
    image_tag_problem,
    is_app_entry,
    resolve_access_principals,
    resolve_cards,
    resolve_image_tag,
    roster_role_by_name,
)
from osprey.docs_links import PERIMETER_LIMITS_URL
from osprey.integrations.canopy import CHANNELS_FILE as CANOPY_CHANNELS_FILE

# The one definition of the session-lifetime default lives in web_auth, which is
# stdlib-only, so importing it here cannot cycle.
from osprey.interfaces.design_system.favicon import favicon_data_uri
from osprey.interfaces.live_switches import STORE_ROOT_ENV as LIVE_SWITCHES_ENV
from osprey.interfaces.web_auth import DEFAULT_SESSION_LIFETIME
from osprey.interfaces.web_terminal.signed_in import openers_value
from osprey.port_layout import _MAX_PORT, default_port, resolve_port_base
from osprey.services.auth_sidecar.roster_env import (
    HISTORY_ALL,
    HISTORY_ORIGIN_VAR,
    READER_SUBJECT_VAR_PREFIX,
    READERS_VAR,
    ROLE_HISTORY_VAR_PREFIX,
    ROSTER_HISTORY_VAR_PREFIX,
    ROSTER_LABEL_VAR_PREFIX,
    env_var_suffix,
    env_var_suffix_collisions,
)

# A stdlib-only leaf of the sidecar: the throttle's defaults and its one
# validity predicate, shared with the sidecar that builds the throttle.
from osprey.services.auth_sidecar.throttle import THROTTLE_DEFAULTS, throttle_problems
from osprey.settings_changes.store import (
    ADMINS_ENV,
    CHANGES_DIR,
    DECISIONS_DIR,
    STORE_ROOT_ENV,
)
from osprey.utils.workspace import SPOOL_DIR_RELPATH, STATE_DIR_RELPATH
from osprey_connectors.posture_store import CONTROL_CONTEXT_DIR_ENV_VAR, STATE_DIR_NAME
from osprey_connectors.workspace import (
    BUILD_DIR_NAME,
    SIMULATOR_LOG_DIR_RELPATH,
    agent_data_base_dir,
)
from osprey_connectors.write_authorization import (
    LEDGER_VIEW_DIR_ENV_VAR,
    REQUESTS_DIR_ENV_VAR,
)

# Package-relative location of the .j2 sources (Tasks 1.3/1.6). Resolved via
# importlib.resources, NOT Path(__file__).parent, so this works from an installed
# wheel too (hatchling ships all of src/osprey as package data).
_TEMPLATE_PACKAGE_PATH = "templates/modules/web_terminals"

_COMPOSE_TEMPLATE = "docker-compose.web.yml.j2"
_NGINX_TEMPLATE = "nginx.conf.j2"
_LANDING_TEMPLATE = "landing.html.j2"

# Output paths are relative to the rendered docker-compose.web.yml.j2 itself, per
# that template's own mount-path contract (nginx/nginx.conf, nginx/landing.html).
_COMPOSE_OUTPUT = "docker-compose.web.yml"
_NGINX_OUTPUT = "nginx/nginx.conf"
_LANDING_OUTPUT = "nginx/landing.html"
# The landing page's render context, for the sidecar that serves the page under
# `landing.visibility: signed_in` (bound as `./build/auth/landing-context.json`).
_LANDING_CONTEXT_OUTPUT = "auth/landing-context.json"
#: Where the sidecar finds that file, inside its container.
LANDING_CONTEXT_CONTAINER_PATH = "/etc/osprey-auth/landing-context.json"
#: The one value of `landing.visibility` that moves the page behind sign-in.
LANDING_SIGNED_IN = "signed_in"
# Bound as `./build/control_identity/` by the template: the identity script
# and its catalog closure.
_CONTROL_IDENTITY_DIR = "control_identity"

# The one button a `names: hidden` users section shows in place of its cards.
_SIGN_IN_LABEL = "Log in to your terminal"

# Per-container constant: every per-user app's service families (web + every
# registry companion family) bind this host, never a routable interface —
# nginx's reverse proxy is the only off-host path. Not
# config-driven: unlike the per-family ports, there is no config knob
# for this, since a facility that wants a per-user port reachable directly
# off-host would defeat the single-origin chokepoint this module exists to
# provide.
_LOOPBACK_BIND_HOST = "127.0.0.1"

#: The TLS seam's listener port when ``modules.web_terminals.tls.port`` is
#: unset: HTTPS's own default rather than a slot in this deployment's port
#: block, since a facility serving the standard port should not have to
#: configure one. A host that cannot bind 443 — unprivileged, or already
#: carrying another deployment's perimeter — names its own port instead, and
#: every consumer of the seam follows the ``tls_port`` value
#: :func:`_auth_tls_context` derives: both ``listen`` lines, the cleartext
#: redirect, the external origin the IdP is registered against and the
#: perimeter deny-list. Defined here, beside the render that stamps it, and
#: imported by ``lint`` for its port-collision check — never restated there,
#: since two spellings of one default is exactly how a collision check comes to
#: reserve a port the template does not use.
TLS_LISTEN_PORT = 443

#: The port the ``https`` scheme itself implies, which a URL therefore omits.
#: Spelled apart from :data:`TLS_LISTEN_PORT` even though both are 443 today:
#: that one is this framework's default for an unset ``tls.port`` and is a
#: choice, while this one is what the scheme means and cannot be chosen.
#: Collapsing them would let a change to the default silently rewrite every
#: derived origin's serialization — a deployment defaulted to 8443 would still
#: advertise ``https://<fqdn>``, an address pointing at 443 where nothing
#: listens.
_HTTPS_DEFAULT_PORT = 443

#: The authentication methods this deployment can actually serve: ``none``
#: (open — every terminal is navigation-only, nginx vouches for every request),
#: ``token`` (the default: no login wall, each user's terminal is entered once
#: through its own ``?token=`` magic link), ``password`` (OSPREY-managed scrypt
#: hashes) and ``oidc`` (Authlib client against a facility IdP). Anything else
#: is a hard config error rather than a forward-compatible passthrough — nginx
#: would emit the ``auth_request`` seam against a sidecar that cannot answer for
#: that method, which does fail closed but only as an unactionable 403 on every
#: request. Consumers never compare against these names: they read the derived
#: booleans :func:`_auth_tls_context` returns beside ``auth_method``.
SUPPORTED_AUTH_METHODS = ("none", "token", "password", "oidc")

#: Layout slot the auth sidecar listens on when ``auth.port`` is unset. It sits
#: in the gateway tier, one above nginx and far below the per-user families
#: (which start a hundred ports up and grow with the roster), so a default-port
#: sidecar can't collide with user N's terminal; lint joins the effective value
#: into its port-collision check. Resolved per deployment rather than pinned
#: here — see :func:`_auth_tls_context`'s ``base``.
_AUTH_PORT_SLOT = "auth"

#: ``modules.web_terminals.auth.throttle`` key -> the ``AttemptThrottle``
#: parameter it sets. The one spelling of the four keys: render, lint and the
#: compose template's context all read it.
AUTH_THROTTLE_KEYS: dict[str, str] = {
    "initial_delay_s": "initial_delay",
    "multiplier": "multiplier",
    "max_delay_s": "max_delay",
    "forget_after_s": "forget_after",
}

_AUTH_THROTTLE_PATH = "modules.web_terminals.auth.throttle"

#: The auth sidecar's identity — the subdirectory of ``var/spool/`` and
#: ``var/state/`` it binds and writes its login and denial events and its
#: revoked sessions to. A FIXED name, unlike every other identity in this file:
#: the sidecar is one service, not a per-user one, and the users its records
#: name are their SUBJECTS rather than their writers. Never a roster username,
#: which is exactly why a user literally named ``sidecar`` collides with it —
#: that user's terminal would bind the same host directories the sidecar writes
#: into, read-write. The render
#: refuses the collision outright (:func:`_check_roster_audit_identities`), and
#: lint reports the same collision earlier, at scaffold time
#: (``web_terminals.reserved_audit_identity``).
AUTH_SIDECAR_AUDIT_IDENTITY = "sidecar"

#: The sidecar image's working directory (its Dockerfile's ``WORKDIR /app``),
#: and so the root its spool and state subdirectories hang under. It runs no
#: OSPREY project — it is a single uvicorn app, with no ``container_project_dir``
#: to anchor on like a render has — but its directories still live at
#: ``var/<zone>/<identity>`` under its own root, so one shape describes every
#: writer in the deployment.
_AUTH_SIDECAR_CONTAINER_ROOT = "/app"

#: Env-var *names* (never values) the sidecar reads its OIDC client credentials
#: from when the config doesn't name its own. The credentials themselves live
#: in ``.env.auth`` and never enter config.yml.
_DEFAULT_OIDC_CLIENT_ID_ENV = "OSPREY_AUTH_OIDC_CLIENT_ID"
_DEFAULT_OIDC_CLIENT_SECRET_ENV = "OSPREY_AUTH_OIDC_CLIENT_SECRET"  # noqa: S105 -- names an environment variable, holds no secret

#: Label key the auth sidecar's service carries the sha256 digest of
#: ``.env.auth``'s content under (repo label convention: dotted ``osprey.*``
#: keys, as in ``osprey.project.name``). Compose bakes
#: ``env_file`` content into a container at CREATION time, and a
#: service-definition change is the only recreate trigger every compose
#: implementation honours — podman-compose in particular never recreates on a
#: content-only file change. Stamping the digest into the definition turns an
#: ``.env.auth`` edit into exactly that trigger. The digest is not a secret:
#: the file's values are high-entropy mints and IdP-issued credentials, and
#: only the hash of the whole file — never a variable's value — is emitted.
AUTH_ENV_DIGEST_LABEL = "osprey.auth.env.digest"

#: Request header nginx carries a user's operator secret to that user's terminal
#: in. The app authenticates every HTTP/WS request against it, so nginx — the
#: single origin in front of every terminal — is what turns "reached the proxy"
#: into "is the operator". Spelled once here because the rendered snippet and
#: the app's own middleware are the two ends of one contract.
TERMINAL_SECRET_HEADER = "X-Osprey-Terminal-Secret"  # noqa: S105 -- names a header, holds no secret

#: Prefix of the per-user environment variable one user's operator secret is
#: minted into (deploy ``.env``) and read back out of (nginx's envsubst pass).
#: Re-exported from
#: :data:`~osprey.deployment.web_terminals.auth_credentials.TERMINAL_SECRET_VAR_PREFIX`
#: rather than spelled again: the mint writes the variable and this module reads
#: it, and a prefix defined twice is a prefix that can be minted one way and
#: referenced another. Kept under a render-side name because the templates and
#: the render errors below refer to it by that name.
TERMINAL_SECRET_ENV_PREFIX = TERMINAL_SECRET_VAR_PREFIX

#: Output-relative directory the per-user nginx *templates* land in — mounted
#: read-only at ``/etc/nginx/templates``, where the base image's entrypoint
#: envsubsts every file into ``NGINX_ENVSUBST_OUTPUT_DIR``. Deliberately a
#: directory of its own, separate from the rendered ``nginx/nginx.conf``: the
#: entrypoint processes the whole directory, so nothing that is not a per-user
#: snippet may live in it.
NGINX_TEMPLATES_OUTPUT_DIR = "nginx/templates"

#: How one per-user snippet is named. The user's own name, not its env-var
#: suffix, so the include the nginx template emits inside that user's location
#: can be spelled from the same ``svc.user`` the location itself is keyed by.
_SECRET_TEMPLATE_PREFIX = "secret-"  # noqa: S105 -- names a template file prefix, holds no secret
_SECRET_TEMPLATE_SUFFIX = ".conf.template"  # noqa: S105 -- names a template file suffix, holds no secret

#: What a roster name may look like once it is a FILENAME and an nginx
#: ``include`` argument. Wider than
#: :data:`~osprey.deployment.web_terminals.roster.USERNAME_CHARSET_RE`, which
#: the deploy path now applies in every auth method (the terminal-secret mint
#: runs whatever ``auth.method`` says, and ``_validate_usernames`` gates it), so
#: on that path this rule is the looser of two and never the one that refuses.
#: It is kept separate because ``render_web_terminals`` is also called with no
#: mint behind it — by lint, by tests, by any caller passing
#: ``terminal_secrets`` for a roster it did not provision — and what turning a
#: name into a FILE makes newly dangerous is narrower than what makes it a bad
#: identity: a name that stops being one path component, ``../`` escaping the
#: templates directory the write seam clears, or a separator splitting the
#: include into two arguments. Each refusal names its own rule, so an operator
#: reading one knows which of the two they broke.
_SECRET_TEMPLATE_NAME_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")

#: What the DERIVED variable suffix must look like. The filename rule above
#: admits ``.`` — legal in a filename and in an nginx ``include`` — while
#: :func:`~osprey.services.auth_sidecar.roster_env.env_var_suffix` maps only
#: ``-`` to ``_``, so ``alice.b`` would derive ``OSPREY_TERMINAL_SECRET_ALICE.B``.
#: That is not a legal environment-variable name: envsubst does not recognize
#: the reference, leaves it in the snippet verbatim, and nginx refuses to start
#: with ``invalid variable name`` — a crash-looping proxy whose error names
#: neither the user nor the config key. Checked separately from the filename so
#: each refusal can say which of the two rules was broken.
_ENV_VAR_SUFFIX_RE = re.compile(r"[A-Z0-9_]+")


def terminal_secret_env_var(username: str) -> str:
    """The environment variable one roster user's operator secret travels in.

    A thin alias of
    :func:`~osprey.deployment.web_terminals.auth_credentials.terminal_secret_var`,
    which is where the name is actually derived. There is one derivation, not
    two agreeing ones: the mint writes this variable into the deploy ``.env``
    and the rendered artifacts reference it, and a name derived twice is a name
    that can be minted one way and read another — which fails as a terminal
    that refuses every request rather than as anything visible at render time.

    The render-side spelling is kept because the templates, the render refusals
    and their tests all name it, and because this module is what a reader of
    the artifacts arrives at first.

    Args:
        username: The roster name, exactly as configured.

    Returns:
        ``OSPREY_TERMINAL_SECRET_<SUFFIX>``, with the suffix from
        :func:`~osprey.services.auth_sidecar.roster_env.env_var_suffix`.
    """
    return terminal_secret_var(username)


def _session_cookie_name(web_port: int) -> str:
    """The browser cookie one user's app hands out, as nginx must spell it.

    Read from the app's own
    :func:`~osprey.interfaces.common_middleware.session_cookie_name` rather than
    re-spelled here. The perimeter forwards exactly this cookie on the locations
    where it injects no operator secret, so a name assembled independently would
    forward a cookie the app does not read — a terminal that cannot hold a
    session, with nothing in either end's config to show why.

    Imported inside the function, like the theme reader further down: this
    module is on the deploy path and the interfaces package pulls in the web
    stack, which a render has no other reason to load.

    Args:
        web_port: The user's allocated ``web`` port — the value the app itself
            publishes as ``OSPREY_WEB_PORT`` and derives the cookie name from.

    Returns:
        ``osprey_terminal_session_<port>``.
    """
    from osprey.interfaces.common_middleware import session_cookie_name

    # ``prefix=""``: the render's own environment says nothing about the
    # container's mount, which is ``/u/<user>`` and scopes no cookie.
    return session_cookie_name(web_port, prefix="")


def _secret_template_path(username: str) -> str:
    """Output-relative path of one user's rendered nginx template snippet."""
    return (
        f"{NGINX_TEMPLATES_OUTPUT_DIR}/{_SECRET_TEMPLATE_PREFIX}{username}{_SECRET_TEMPLATE_SUFFIX}"
    )


def _secret_template_content(username: str) -> str:
    """One user's snippet: a single ``proxy_set_header`` naming that user's variable.

    Built here rather than as a ``.j2`` under ``templates/`` because it is one
    directive with one substitution, and because the file is an *nginx* template
    — its ``${...}`` is resolved by the container's envsubst pass at start, not
    by Jinja2 at render time. That is the whole mechanism: the secret's value
    never enters a rendered artifact, so nothing on disk in ``build/`` (or in a
    git status, or in an image layer) holds it.

    The comment lines carry no ``$`` for the same reason — envsubst does not
    know what a comment is, and would substitute a bare ``$NAME`` inside one.

    The substitution is QUOTED, which decides how a blank variable fails. envsubst
    resolves a present-but-empty variable to nothing, and the compose carrier
    guarantees the variable is always present (``${VAR:-}``), so a blank entry in
    the deploy ``.env`` reaches nginx as an empty substitution. Unquoted that
    emits ``proxy_set_header X-Osprey-Terminal-Secret ;`` — not a directive nginx
    accepts, so the proxy refuses to start and EVERY user's terminal is down over
    one blank variable, with an error naming a generated file rather than the
    roster. Quoted it emits an empty header value, which only that user's app
    refuses (it fails closed on a credential that does not match), so the blast
    radius of one blank variable is the one user it belongs to. The trade is
    deliberate: a quieter failure for a narrower one, on a condition the deploy
    gate (``_provision_terminal_secrets``) already refuses ahead of the render.
    """
    return (
        f"# Rendered by OSPREY (osprey.deployment.web_terminals.render).\n"
        f"# Injects {username}'s operator secret into requests proxied to that\n"
        f"# user's terminal. Included only from that user's own /u/ location,\n"
        f"# so no terminal ever sees another user's secret. The value\n"
        f"# is substituted by nginx's entrypoint at container start from\n"
        f"# {terminal_secret_env_var(username)}, and appears in no rendered artifact.\n"
        f"proxy_set_header {TERMINAL_SECRET_HEADER} "
        f'"${{{terminal_secret_env_var(username)}}}";\n'
    )


#: The history page's gate snippet, by the name its ``include`` and its rendered
#: template share. Outside the ``secret-<user>`` namespace, so no roster name
#: can ever be rendered to the same file.
_HISTORY_GATE_SNIPPET = "history-gate"


def _history_gate_template_path() -> str:
    """Output-relative path of the history page's rendered nginx template snippet."""
    return f"{NGINX_TEMPLATES_OUTPUT_DIR}/{_HISTORY_GATE_SNIPPET}{_SECRET_TEMPLATE_SUFFIX}"


def _history_gate_template_content() -> str:
    """The history page's snippet: the gate secret the history app accepts.

    The same mechanism as a roster user's snippet (see
    :func:`_secret_template_content`), naming the one variable the history
    app's gate file carries. The file reaches nginx as its ``env_file``, so the
    value is substituted at container start and appears in no rendered
    artifact; quoted for the same reason, and with no ``$`` in a comment.
    """
    env_var = agent_record_credentials.HISTORY_GATE_ENV
    return (
        "# Rendered by OSPREY (osprey.deployment.web_terminals.render).\n"
        "# Injects the history page's gate secret into requests proxied to the\n"
        "# history app. Included only from the history page's origin's history\n"
        "# location, after the sign-in check. The value is substituted by nginx's\n"
        f"# entrypoint at container start from {env_var}, and appears in no\n"
        "# rendered artifact.\n"
        f'proxy_set_header {TERMINAL_SECRET_HEADER} "${{{env_var}}}";\n'
    )


def clear_nginx_templates_dir(dest: Path | str) -> list[Path]:
    """Empty the rendered nginx-templates directory beneath *dest*.

    Called by the write seam **before** it writes a render's output, and
    unconditionally — including on a render that carries no secrets at all.
    Without it a decommissioned user's snippet survives every later re-render:
    the base image's entrypoint envsubsts *every* file in the mounted templates
    directory, so nginx would keep emitting a ``proxy_set_header`` for a user
    who is no longer on the roster, from a variable the deploy ``.env`` may
    still hold. Stale routing is caught by the roster verbs re-rendering
    ``nginx.conf``; a stale *snippet* is not, because nothing else ever
    overwrites it.

    The whole subtree goes, not just the files sitting directly in it: the
    entrypoint walks the mounted directory recursively (a template in a
    subdirectory is processed into the matching subdirectory of the output),
    so a leftover one level down is exactly as live as one at the top. Removing
    the directory and recreating it empty is safe because it is nothing but
    render output in the disposable ``build/`` zone — unlike its parent, which
    holds ``nginx.conf`` and ``landing.html`` and is left untouched.

    The directory is recreated even when there was nothing to remove, because
    the nginx service bind-mounts it: a missing source is materialized by the
    container runtime as a root-owned directory (or refused outright), which is
    a confusing failure for a deployment that simply has no snippets yet.

    Args:
        dest: The artifacts destination the render mapping's relative paths are
            written beneath (``<repo>/build`` on every deploy path).

    Returns:
        Every file removed, in sorted order — empty on a first render, where the
        directory does not exist yet.
    """
    directory = Path(dest) / NGINX_TEMPLATES_OUTPUT_DIR
    removed: list[Path] = []
    if directory.is_dir():
        removed = sorted(path for path in directory.rglob("*") if path.is_file())
        shutil.rmtree(directory)
    directory.mkdir(parents=True, exist_ok=True)
    return removed


def _terminal_secret_artifacts(
    services: list[dict[str, Any]], terminal_secrets: dict[str, str], *, inject_secret: bool
) -> dict[str, str]:
    """Build one nginx template snippet per roster user whose location injects one.

    Every roster user is CHECKED — the four refusals below cover the whole
    roster, because every user's container reads its own secret whatever the
    perimeter does with it — but a snippet is written only when the
    ``/u/<user>/`` locations actually ``include`` one. That is exactly the
    predicate nginx.conf.j2 emits the include under (``inject_secret``),
    spelled here the same way so the two cannot disagree: a snippet with no
    include is a dead secret, an include with no snippet is a proxy that
    refuses to start.

    Under ``token`` a snippet would be a plaintext operator secret substituted
    into the nginx container's filesystem for no reader: nginx injects no
    header at all there (the browser reaches the app through that user's own
    ``?token=`` exchange). Not written, so the invariant the nginx ``-T`` tests
    reason about — every file under ``/etc/nginx/osprey`` is included by
    exactly one location — holds by construction rather than by luck.

    Args:
        services: The resolved per-user service entries (``user`` is read).
        terminal_secrets: ``{username: secret}`` as provisioned into the deploy
            ``.env``. Only the KEYS are used — a value is read solely to refuse
            an absent one, and is never rendered anywhere.
        inject_secret: Whether nginx injects the operator secret on the
            ``/u/<user>/`` locations at all — the ``inject_secret`` boolean of
            :func:`_auth_tls_context` (true for ``none``, ``password`` and
            ``oidc``; false for ``token``). ``False`` means no location
            includes anything, so no snippet is written.

    Returns:
        ``{output-relative path: content}``, one entry per injecting roster
        user — empty when nothing injects.

    Raises:
        ValueError: On any of four fail-closed conditions — a roster name that
            is not usable as a single filename (see
            :data:`_SECRET_TEMPLATE_NAME_RE`), a name whose derived variable is
            not a legal environment-variable name (see
            :data:`_ENV_VAR_SUFFIX_RE`), two names that derive the SAME
            variable, or a user with no non-blank secret. Each of the four
            fails invisibly if it is allowed through: an illegal variable name
            is left verbatim by envsubst and kills nginx at start with
            ``invalid variable name``; two users sharing a variable share one
            secret, which is the isolation this carrier exists to establish; a
            blank secret renders a header that substitutes to empty, which nginx
            accepts and the app then refuses on every request — a terminal that
            401s behind a healthy-looking proxy, with nothing in the render to
            explain it. Every message names the offending user and variable.
    """
    unusable = [
        service["user"]
        for service in services
        if not _SECRET_TEMPLATE_NAME_RE.fullmatch(service["user"])
    ]
    if unusable:
        named = ", ".join(repr(name) for name in unusable)
        raise ValueError(
            f"modules.web_terminals.users {named} cannot carry an operator secret: "
            "each roster name becomes a single snippet filename under "
            f"{NGINX_TEMPLATES_OUTPUT_DIR}/ and the argument of the nginx `include` "
            "that reads it, so a name that is not one plain path component would "
            f"write outside that directory or split the directive. Rename them to "
            f"match {_SECRET_TEMPLATE_NAME_RE.pattern!r}"
        )
    illegal = [
        service["user"]
        for service in services
        if not _ENV_VAR_SUFFIX_RE.fullmatch(env_var_suffix(service["user"]))
    ]
    if illegal:
        named = ", ".join(f"{name!r} ({terminal_secret_env_var(name)})" for name in illegal)
        raise ValueError(
            f"modules.web_terminals.users {named} derive an illegal environment-variable "
            "name for their operator secret. env_var_suffix() only uppercases and maps "
            "'-' to '_', so any other punctuation survives into the variable: nginx's "
            "envsubst leaves such a reference verbatim and nginx then refuses to start "
            "with `invalid variable name`, which says nothing about the roster. Rename "
            f"them so the derived suffix matches {_ENV_VAR_SUFFIX_RE.pattern!r}"
        )
    collisions = env_var_suffix_collisions([service["user"] for service in services])
    if collisions:
        detail = "; ".join(
            f"{', '.join(repr(name) for name in names)} all key "
            f"{TERMINAL_SECRET_ENV_PREFIX}{suffix}"
            for suffix, names in collisions.items()
        )
        raise ValueError(
            f"modules.web_terminals.users collide on their operator-secret variable "
            f"({detail}): colliding names would share one secret, so nginx would inject "
            "the same credential into both terminals and neither could tell the two "
            "operators apart. Rename one of them. Checked whatever auth.method says, "
            "unlike the sidecar's own collision gate — this carrier is rendered even "
            "with authentication off, and the isolation it provides is the same"
        )
    missing = [
        service["user"]
        for service in services
        if not str(terminal_secrets.get(service["user"], "") or "").strip()
    ]
    if missing:
        named = ", ".join(f"{name} ({terminal_secret_env_var(name)})" for name in missing)
        raise ValueError(
            f"modules.web_terminals.users {named} have no operator secret. Every roster "
            "user needs one: nginx injects it as the "
            f"{TERMINAL_SECRET_HEADER} header on that user's location, and a terminal "
            "reached without it refuses every request. Mint the missing variables into "
            "the deploy .env (osprey up does this in preflight) and re-render"
        )
    if not inject_secret:
        return {}
    return {
        _secret_template_path(service["user"]): _secret_template_content(service["user"])
        for service in services
    }


def _container_agent_data_dir(config: Any, container_project_dir: str) -> str:
    """Where a per-user container's agent-data volume mounts, as that container sees it.

    The mount target has to be the directory the process inside the container
    actually writes to, and that directory is decided by ``agent_data.base_dir``
    — the same key :func:`osprey_connectors.workspace.resolve_agent_data_root`
    resolves at runtime, anchored on the config's ``project_root`` (in-container:
    *container_project_dir*). Derived through the shared
    :func:`~osprey_connectors.workspace.agent_data_base_dir` reader for that reason:
    a literal here is a second, silent spelling of the same setting, and a
    project that relocates its agent-data root would mount the volume at the old
    path while the agent writes to the new one — an unbacked directory in the
    container's writable layer, discarded at the next recreate.

    The join happens here rather than in the template because an absolute
    ``base_dir`` names the same absolute path on both sides and must NOT be
    re-anchored under the project directory; a template-level
    ``{{ dir }}/{{ base }}`` concatenation cannot make that distinction.

    Known limit: a ``~``-relative ``base_dir`` is anchored here like any other
    relative path, while ``anchored_path`` expands it against the container's
    ``HOME`` — which the compose template sets to ``/data/claude-config``. Such
    a project's agent data therefore lands in the claude-config volume rather
    than the agent-data one: misfiled, but persisted by the claude-config volume,
    so this is not the unbacked-directory data loss above (the agent-data volume
    then mounts over an empty ``~`` directory and holds nothing). Left unhandled rather
    than expanded here because resolving it would mean spelling that ``HOME``
    path a second time in this module, free to drift from the template that
    actually sets it — the same duplication this function exists to remove.
    """
    base = PurePosixPath(agent_data_base_dir(config))
    if base.is_absolute():
        return base.as_posix()
    return (PurePosixPath(container_project_dir) / base).as_posix()


def _container_bundle_dir(config: Any, container_project_dir: str) -> str | None:
    """Where the deployment's knowledge bundle mounts, as this container sees it.

    The per-service counterpart of :func:`_container_agent_data_dir`, and derived
    the same way and for the same reason: the mount target has to be the
    directory the processes inside the container actually read — the OKF panel
    and the ``facility_knowledge`` MCP server both resolve it from
    ``facility_knowledge.bundle_path``, anchored on the config's ``project_root``,
    which in-container is *container_project_dir*. A literal here would be a
    second spelling of that key, free to drift.

    Per-service rather than one shared path, because renders differ: two
    renders built from different projects have different
    ``container_project_dir`` values, so the same configured
    ``facility/knowledge`` resolves to two different in-container paths and
    a single hardcoded target would mount the bundle where only one of them
    looks. An ABSOLUTE ``bundle_path`` names the same absolute path on both
    sides and is NOT re-anchored — the same distinction
    :func:`_container_agent_data_dir` makes, and the same reason the join happens
    in Python rather than as a template concatenation.

    Known limit, shared with its sibling: the path is read from the DEPLOY
    config, not from each render's own ``config.yml``. A render that relocates
    its bundle relative to what the deploy config declares would have the
    directory bound at the deploy's path while its readers look at the render's
    — visible as an empty bundle, not as silent data loss, since nothing writes
    to an unmounted target here. Reading it per render would mean this function
    touching disk, which :func:`render_web_terminals` is contractually forbidden
    from doing.

    :return: The in-container mount target, or ``None`` when the deployment
        configures no bundle at all.
    """
    knowledge = as_dict(as_dict(config).get("facility_knowledge"))
    raw = knowledge.get("bundle_path")
    if not isinstance(raw, str) or not raw.strip():
        return None
    base = PurePosixPath(raw.strip())
    if base.is_absolute():
        return base.as_posix()
    return (PurePosixPath(container_project_dir) / base).as_posix()


def _container_mirror_dir(config: Any, container_project_dir: str) -> str | None:
    """Where the deployment's ARIEL qmd mirror mounts, as this container sees it.

    The mirror counterpart of :func:`_container_bundle_dir`, derived the same
    way and for the same reason: the target has to be the directory the
    exporter inside the container actually WRITES — it resolves
    ``ariel.enhancement_modules.qmd_export.mirror_path`` against the project
    root, which in-container is *container_project_dir* — or the bind covers
    nothing and the container's own logbook enhancements land in its writable
    layer, unindexed by the sidecar and gone at the next recreate. Read through
    the one reader every other consumer of the key uses
    (:func:`~osprey.deployment.compose_generator.configured_ariel_mirror_path`),
    ``settings`` winning over the module block exactly as the exporter merges
    them. Absolute values are not re-anchored, as for the bundle. Same known
    limit as its sibling: the path is read from the DEPLOY config, not each
    render's own, and the lint reports a render that relocated it.

    :return: The in-container mount target, or ``None`` when the deployment
        writes no mirror at all.
    """
    from osprey.deployment.compose_generator import configured_ariel_mirror_path

    raw = configured_ariel_mirror_path(as_dict(config))
    if raw is None:
        return None
    base = PurePosixPath(raw)
    if base.is_absolute():
        return base.as_posix()
    return (PurePosixPath(container_project_dir) / base).as_posix()


def _zone_mounts(container_root: str, identity: str) -> dict[str, str]:
    """Both ends of *identity*'s spool and state binds.

    ``spool_mount_source``/``container_spool_dir`` and
    ``state_mount_source``/``container_state_dir``: the host side
    ``./var/<zone>/<identity>`` and the container side
    ``<container_root>/var/<zone>/<identity>``, which is also the value the
    container's ``OSPREY_SPOOL_DIR``/``OSPREY_STATE_DIR`` carries. Derived from
    one identity and the zone constants, never literals, so the path a
    container is mounted at and the path its writer resolves cannot be spelled
    apart.

    PER IDENTITY, which is the isolation: alice's container is handed binds to
    ``var/spool/alice`` and ``var/state/alice`` and nothing else under either
    zone, so bob's files are not merely unreadable to it — they are not in its
    filesystem at all.
    """
    mounts: dict[str, str] = {}
    for zone, relpath in (("spool", SPOOL_DIR_RELPATH), ("state", STATE_DIR_RELPATH)):
        mounts[f"{zone}_mount_source"] = repo_relative_mount_source(f"{relpath}/{identity}")
        mounts[f"container_{zone}_dir"] = (
            PurePosixPath(container_root) / relpath / identity
        ).as_posix()
    return mounts


def _container_control_context_dir(container_agent_data_dir: str, identity: str) -> str:
    """Where *identity*'s terminal writes its control-context record, INSIDE its container.

    The mount target half of the control-context bind, and the value the
    service's ``OSPREY_CONTROL_CONTEXT_DIR`` carries. Anchored on this
    service's own ``container_agent_data_dir`` — already resolved by
    :func:`_container_agent_data_dir` from ``agent_data.base_dir`` — because
    ``<agent-data root>/<STATE_DIR_NAME>/<identity>`` is exactly where the
    writer inside resolves its state directory. A target anchored anywhere else
    points the mount and the writer at two different directories, and nothing
    reports it: the chip flips, the record lands in the container's writable
    layer, and every owned write in the deployment goes on as if nothing were
    narrowed.

    The ``control_target`` half is :data:`~osprey_connectors.posture_store.STATE_DIR_NAME`,
    never a literal, for the reason that constant exists: a record the writer
    puts in one directory and a reader looks for in another is a narrowing that
    silently never applies.

    PER IDENTITY, like the spool zone: a container is handed its own record
    directory and nothing else under the tree, so another user's record is not
    merely unreadable to it — it is not in its filesystem, to read or to
    overwrite with a narrowing that user never made.
    """
    return (PurePosixPath(container_agent_data_dir) / STATE_DIR_NAME / identity).as_posix()


def _control_context_mount_source(config: Any, identity: str) -> str:
    """The HOST side of *identity*'s control-context bind, as compose reads it.

    The same directory as :func:`_container_control_context_dir` names inside
    the container, spelled for the host — ``./var/agent_data/control_target/<identity>``
    for a stock project. Read from ``agent_data.base_dir`` through the shared
    :func:`~osprey_connectors.workspace.agent_data_base_dir` reader, because that key
    is what the deploy path provisions the tree under at 2770
    (``_ensure_agent_data_structure`` on build, ``deploy_up_web_terminals`` on
    the way up). A literal ``var/agent_data`` here would bind a host directory
    the deploy never creates, which the container runtime then creates
    root-owned — so the dropped account inside can write nothing and the chip
    fails closed on a deployment that changed nothing about control.

    Spelled through the shared bind-source rule with no repo root to resolve
    against, like every other source this module emits:
    :func:`render_web_terminals` reads no filesystem. An ABSOLUTE ``base_dir``
    is therefore left absolute, naming the same path on both sides of the bind
    — the same distinction :func:`_container_agent_data_dir` makes, and the
    reason this is derived in Python rather than by stripping the project
    anchor off the container path in the template.
    """
    base = PurePosixPath(agent_data_base_dir(config))
    return repo_relative_mount_source((base / STATE_DIR_NAME / identity).as_posix())


def _channel_catalog_mounts(config: Any) -> list[str]:
    """The read-only bind of the build's channel catalog, when the build staged one.

    ``osprey build`` writes ``build/web_terminals/channels.json`` (see
    :func:`osprey.deployment.compose_generator.stage_web_terminal_channel_snapshot`)
    when the deployment has channels to suggest, and removes it when it has
    none. Every web container then sees it at the one constant path the
    per-user CANOPY panel is told (``CANOPY_CHANNELS_FILE``). This is the
    render's one look at the disk, and it is a look at the build's own output:
    a bind to a missing file would make the runtime create an empty directory
    in its place, so the line is emitted only when the file is there, and
    without it the panel answers ``/channels`` with 404.
    """
    relative = Path(BUILD_DIR_NAME) / WEB_TERMINAL_CHANNEL_SNAPSHOT
    if not (Path(resolve_repo_root(config)) / relative).is_file():
        return []
    return [f"{repo_relative_mount_source(relative.as_posix())}:{CANOPY_CHANNELS_FILE}:ro"]


def _launch_token_env_vars(
    entry: dict[str, Any],
    launch_token_renders: dict[str, set[str]] | None,
    application_token_renders: Mapping[str, set[str]] | None = None,
) -> list[str]:
    """The launch-token variable names ONE roster entry is handed, in render order.

    Entitlement is decided per render AND per lane, because each plan lane is a
    whole bridge stack armed by its own token and a deployment can arm writes on
    its virtual-accelerator lane while its live lane stays read-only. Handing an
    entitled render every rendered lane's token would let a launch approved
    against one machine be replayed against the other.

    :param entry: One resolved roster entry.
    :param launch_token_renders: ``{lane: renders}`` — see
        :func:`render_web_terminals`.
    :param application_token_renders: ``{token_env: renders}`` — see
        :func:`render_web_terminals`.
    :return: ``<PREFIX>_LAUNCH_TOKEN`` for each lane this entry may arm, then each
        application token it was granted; empty when it may arm none.
    """
    render = entry.get("render")
    entitled_by_lane = launch_token_renders or {}
    lane_tokens = [
        f"{lane_env_prefix(lane)}_LAUNCH_TOKEN"
        for lane in LANE_KEYS
        if render in entitled_by_lane.get(lane, set())
    ]
    application_tokens = sorted(
        token_env
        for token_env, renders in (application_token_renders or {}).items()
        if render in renders
    )
    return [*lane_tokens, *application_tokens]


#: The auth sidecar's compose service key in ``docker-compose.web.yml``. Every
#: invocation that addresses the sidecar by name reads it from here.
AUTH_SERVICE_NAME = "auth"

#: The reverse proxy's compose service key in ``docker-compose.web.yml``; read
#: wherever the proxy is addressed by name.
NGINX_SERVICE_NAME = "nginx"


class WebStackServiceNames(NamedTuple):
    """The compose service keys ``docker-compose.web.yml`` renders, by what each serves.

    Attributes:
        proxy: The reverse proxy's key.
        auth: The auth sidecar's key, or ``None`` when the auth method runs none.
        terminals: Each roster card's name to its terminal's key, in roster order.
    """

    proxy: str
    auth: str | None
    terminals: dict[str, str]

    def names(self) -> list[str]:
        """Every key: the proxy, the sidecar if any, then the terminals."""
        return [self.proxy, *([self.auth] if self.auth else []), *self.terminals.values()]


def web_stack_service_names(config: Any) -> WebStackServiceNames:
    """The service keys ``docker-compose.web.yml`` renders for *config*.

    The overlay's template keys every service it renders by this answer: the
    reverse proxy always, the auth sidecar when the auth method runs one, and
    one terminal per roster card. The roster is resolved with ``strict=False``,
    so this never refuses a roster: wherever :func:`render_web_terminals`
    renders, the strict resolve it runs names the same cards, and wherever that
    resolve refuses, nothing is rendered and the refusal is its own. It reads
    the config alone, so the keys are known before any of the overlay's disk
    inputs are provisioned.

    :param config: The deployment configuration
    :return: The proxy's, the sidecar's and each terminal's key
    :raises ValueError: ``auth.method`` names a method that does not exist
        (:func:`_auth_tls_context`).
    """
    root = as_dict(config)
    web_terminals = as_dict(as_dict(root.get("modules")).get("web_terminals"))
    cards = resolve_cards(web_terminals, as_dict(root.get("registry")), strict=False)
    return WebStackServiceNames(
        proxy=NGINX_SERVICE_NAME,
        auth=AUTH_SERVICE_NAME if _auth_tls_context(web_terminals)["sidecar_active"] else None,
        terminals={card["name"]: WEB_SERVICE_PREFIX + card["name"] for card in cards},
    )


def _settings_changes_mounts(login: str, admin: bool) -> list[str]:
    """One login's binds of the settings-change request store, finished.

    Every login writes only its own ``changes/<login>`` and reads only its own
    ``decisions/<login>``. An admin reads every login's ``changes/`` and writes
    the whole ``decisions/`` side; its own ``changes/<login>`` nests read-write
    inside the read-only side. Source and target come from the same login, so
    a terminal cannot be given another login's directory.
    """
    source = repo_relative_mount_source(settings_changes_relpath())
    target = SETTINGS_CHANGES_CONTAINER_DIR

    def bind(path: str, read_only: bool) -> str:
        return f"{source}/{path}:{target}/{path}" + (":ro" if read_only else "")

    own_changes = bind(f"{CHANGES_DIR}/{login}", False)
    if admin:
        return [bind(CHANGES_DIR, True), own_changes, bind(DECISIONS_DIR, False)]
    return [own_changes, bind(f"{DECISIONS_DIR}/{login}", True)]


def _live_switches_mounts(login: str, admin: bool) -> list[str]:
    """One login's bind of the live-switch store, finished.

    An admin binds only its own ``<login>`` directory, read-only, AT the
    store's container path; every other login binds nothing. The service is
    the store's one writer, so no terminal is handed a writable path into it.
    """
    if not admin:
        return []
    source = repo_relative_mount_source(live_switches_relpath())
    return [f"{source}/{login}:{LIVE_SWITCHES_CONTAINER_DIR}:ro"]


def render_web_terminals(
    config: Any,
    auth_env_digest: str | None = None,
    dispatcher_renders: set[str] | None = None,
    ariel_renders: set[str] | None = None,
    launch_token_renders: dict[str, set[str]] | None = None,
    application_token_renders: Mapping[str, set[str]] | None = None,
    graphdb_renders: set[str] | None = None,
    facility_bundle_renders: set[str] | None = None,
    facility_bundle_gid: int | None = None,
    canopy_renders: set[str] | None = None,
    ariel_mirror_renders: set[str] | None = None,
    ariel_mirror_gid: int | None = None,
    archiver_credential_renders: dict[str, tuple[str, ...]] | None = None,
    archiver_ca_bundle_renders: dict[str, tuple[str, ...]] | None = None,
    channel_directory_credential_renders: dict[str, tuple[str, ...]] | None = None,
    channel_directory_ca_bundle_renders: dict[str, tuple[str, ...]] | None = None,
    phoebus_handle_renders: set[str] | None = None,
    stop_grace_renders: dict[str, int] | None = None,
    terminal_secrets: dict[str, str] | None = None,
    proxy_env_names: tuple[str, ...] = (),
    facility_name: str = "",
    shared_titles: Mapping[str, str] | None = None,
    agent_record_login_digests: Mapping[str, str] | None = None,
    settings_admin_renders: set[str] | None = None,
) -> dict[str, str]:
    """Render the compose overlay, nginx fragment, and landing page for one facility config.

    Args:
        config: The parsed facility config, read defensively as nested dicts (same
            convention as :func:`osprey.deployment.web_terminals.lint.lint_web_terminals`
            — no assumption that ``config`` is a particular schema/dataclass type).
            Deterministic: the same inputs always render the same three artifacts,
            with no clock/random inputs and one filesystem input only — whether
            the build staged ``build/web_terminals/channels.json`` (see
            :func:`_channel_catalog_mounts`) — which is why the digest below
            arrives as a parameter instead of being read from disk here.
        auth_env_digest: sha256 hex digest of ``.env.auth``'s current content,
            emitted as the :data:`AUTH_ENV_DIGEST_LABEL` label on the auth
            sidecar's service so a content change becomes a service-DEFINITION
            change — the one recreate trigger every compose implementation
            honours. The deploy path computes it via
            :func:`osprey.deployment.web_terminals.artifacts.write_web_terminal_artifacts`;
            ``None`` (the default, and the ``osprey scaffold web-terminals
            render`` path, which has no project root to digest) emits no label —
            harmless, because every ``osprey up`` re-renders through the
            artifacts seam with a current digest before its ``up``, so a
            label-less render can never reach a running stack stale.
        dispatcher_renders: Render names whose project declares the EVENTS
            panel, and whose users therefore need the event dispatcher's bearer
            token. Resolved from disk by
            :func:`osprey.deployment.web_terminals.roster.renders_needing_dispatcher_token`
            and passed in for the same reason ``auth_env_digest`` is: this
            function reads no filesystem. Each such user gets
            ``EVENT_DISPATCHER_TOKEN`` in its OWN ``environment:`` block,
            interpolated by compose from the deploy ``.env`` — never written
            into this rendered artifact, and never into the shared
            ``.env.users``, which every user's container reads (see
            :func:`osprey.deployment.web_terminals.env_production._build_env_production_subset`).
            That split IS the tier boundary: a read-only render must not hold a
            credential that can fire triggers. ``None`` (the default, and the
            ``osprey scaffold web-terminals render`` path, which has no project
            root to resolve against) emits no token line at all.
        ariel_renders: Render names whose project configures ARIEL, and whose
            users therefore need the Postgres password ``osprey up`` minted into
            the deploy ``.env`` (see
            :func:`osprey.deployment.web_terminals.roster.renders_needing_ariel_password`).
            Same placement and same reason as ``dispatcher_renders``: both ARIEL
            consumers inside the container — the panel's server and the ``ariel``
            MCP server — resolve their DSN through
            :func:`osprey.services.ariel_search.config.resolve_ariel_dsn`, which
            reads ``ARIEL_DB_PASSWORD`` from the environment and otherwise falls
            back to the shipped default, so a container that never receives it
            authenticates with the wrong password against a Postgres initialized
            with the minted one. ``None`` emits no line.
        launch_token_renders: ``{lane: render names}`` — which renders are
            entitled to arm a queue start on which plan lane, resolved from disk
            by
            :func:`osprey.deployment.web_terminals.roster.renders_needing_launch_token_by_lane`.
            Same placement and same reason as ``dispatcher_renders`` — see that
            argument for why a per-render credential belongs in the per-user
            ``environment:`` block and never in the shared ``.env.users``.
            Keyed by lane because each lane is a whole bridge stack armed by its
            own ``<PREFIX>_LAUNCH_TOKEN``: a deployment whose baseline is a live
            machine arms its virtual-accelerator lane alone, and a render
            entitled there must not also hold the live lane's token. The tier
            boundary bites hardest here: the token is what lets the ``bluesky``
            MCP server arm a queue start without a second confirmation, so a
            read-only render holding it would be able to move hardware. A lane
            no render may arm is absent from the map (an empty set grants the
            same nothing). ``None`` emits no line for any user.
        application_token_renders: ``{token_env: render names}`` — the renders
            the shell gate cleared to hold each application launch token,
            :attr:`~osprey.deployment.web_terminals.artifacts.LaunchTokenEntitlement.by_token_env`
            as it came back, never recomputed. Same per-user placement as
            ``launch_token_renders``. ``None`` emits no line.
        graphdb_renders: Render names whose project configures a graph store,
            and whose users therefore need the Neo4j password ``osprey up``
            minted into the deploy ``.env`` (see
            :func:`osprey.deployment.web_terminals.roster.renders_needing_graphdb_password`).
            Same placement and same reason as ``dispatcher_renders``: the
            consumer is the ``graph`` MCP server inside the container, which
            resolves what to dial and with which password through
            :func:`osprey.deployment.graphdb_service.resolve_graphdb_connection`
            — that reads ``GRAPHDB_PASSWORD`` from the environment and otherwise
            falls back to the shipped default, so a container that never
            receives it authenticates with the wrong password against a store
            initialized with the minted one, and every graph query fails on
            auth. Unlike ``launch_token_renders`` this set is not a tier
            boundary: Neo4j has one write-capable account, and read-only-ness is
            enforced by that server's read transactions rather than by which
            render holds the credential. ``None`` emits no line.
        facility_bundle_renders: Render names whose project names a
            ``facility_knowledge.bundle_path``, and whose container therefore
            gets the deployment's knowledge bundle bind-mounted (see
            :func:`osprey.deployment.web_terminals.roster.renders_needing_facility_bundle`).
            Resolved from disk and passed in for the same reason the credential
            sets are. Unlike them this grants a MOUNT rather than a secret, so it
            is not a tier boundary: the bundle is the same corpus every entitled
            render reads, and the tier that matters for it is decided by what
            the agent inside is allowed to write. ``None`` emits no mount for
            any user.
        facility_bundle_gid: Group id of the bundle directory on the host,
            resolved from disk by
            :func:`osprey.deployment.compose_generator.shared_corpus_group_add`
            (which answers ``None`` under rootless podman) and
            emitted as ``group_add:`` on every entitled service. Setgid decides
            which group new files are OWNED by, not which groups a process
            belongs to, so membership has to be granted separately, and this
            gid is the RUNTIME half of that grant — it reaches the container's
            INITIAL process. In a framework-built image the membership the
            serving process keeps comes from the entrypoint's own root-phase
            ``/etc/group`` join for ``OSPREY_FACILITY_BUNDLE_DIR`` instead,
            because ``gosu`` re-derives supplementary groups from that file for
            the target user and discards whatever the runtime granted. The
            runtime half is what carries access where that join never runs: a
            container started with ``--user`` takes the entrypoint's non-root
            branch, which skips both the join and the drop, as does any image
            started without this framework's entrypoint at all. ``None`` (the
            directory does not exist yet, or a platform with no gids) emits no
            ``group_add``, which is the honest render rather than a guessed
            group.
        ariel_mirror_renders: Render names whose project runs an ARIEL qmd
            export that writes a mirror, and whose container therefore gets the
            deployment's mirror directory bind-mounted at the path its own
            exporter writes (see
            :func:`osprey.deployment.web_terminals.roster.renders_needing_ariel_mirror`).
            Same placement and same reason as ``facility_bundle_renders``:
            a mount, not a secret, resolved from disk and passed in. Without it
            an entry enhanced inside that container is written into the
            container's writable layer — never indexed by the sidecar, gone at
            the next recreate. ``None`` emits no mount for any user.
        ariel_mirror_gid: Group id of the mirror directory on the host, for
            the same ``group_add:`` reason as ``facility_bundle_gid``. ``None``
            emits no group for it.
        archiver_credential_renders: ``{render_name: (env_var_name, ...)}``
            for the renders whose archiver connector authenticates, resolved
            from disk by
            :func:`osprey.deployment.web_terminals.roster.renders_needing_archiver_credentials`.
            Same placement and same reason as ``dispatcher_renders``; a map
            rather than a set because the connector reads the variables its own
            block names under ``auth:`` (``auth.token_env``, or
            ``auth.password_env``), and each becomes one line in the user's
            ``environment:`` block carrying exactly that name (the
            demo preset spells it ``MONGO_ROOT_PASSWORD``, which
            ``osprey up`` mints). Without it the agent's every archiver read
            fails with "Environment variable '…' is not set" while the same
            project works on the single-user host path, which reads the whole
            deploy ``.env``. ``None`` emits no line.
        archiver_ca_bundle_renders: ``{render_name: (ca_path,)}`` for the
            renders whose archiver block names a host CA file under
            ``tls.ca_bundle``, resolved from disk by
            :func:`osprey.deployment.web_terminals.roster.renders_needing_archiver_ca_bundles`.
            Each file is bind-mounted read-only at the same path into the
            user's container, so the key names one file on the host and in the
            container. ``None`` emits no mount.
        channel_directory_credential_renders: ``{render_name: (env_var_name, ...)}``
            for the renders whose channel directory services authenticate, resolved
            from disk by
            :func:`osprey.deployment.web_terminals.roster.renders_needing_channel_directory_credentials`.
            Same placement and reason as ``archiver_credential_renders``: the
            directory, the alarm log, the alarm feed and the put log each read
            the variable their own block names under ``auth:``. ``None`` emits
            no line.
        channel_directory_ca_bundle_renders: ``{render_name: (ca_path, ...)}`` for
            the renders whose channel directory blocks name a host CA file under
            ``tls.ca_bundle``, mounted as ``archiver_ca_bundle_renders`` mounts
            the archiver's. ``None`` emits no mount.
        settings_admin_renders: Render names whose rendered config sets
            ``web.config_panel.enabled``: the admin login's access level. Each
            login on one is a settings admin — named to every terminal in
            ``OSPREY_SETTINGS_ADMINS`` and given both sides of the request
            store (see :func:`_settings_changes_mounts`). Resolved from disk
            and passed in for the same reason as ``dispatcher_renders``.
            ``None`` makes no login an admin.
        canopy_renders: Render names whose project shows the CANOPY panel
            (:func:`osprey.deployment.web_terminals.roster.renders_declaring_panel`).
            Each such user's service binds every screen set the deploy config
            declares under ``web.panels.canopy.screen_sets`` read-only into its
            screen library
            (:func:`osprey.deployment.compose_generator.canopy_screen_set_mounts`).
            Resolved from disk and passed in for the same reason as
            ``dispatcher_renders``. ``None`` emits no mount.
        phoebus_handle_renders: Render names whose project runs a Phoebus
            MCP server and does not set ``phoebus.require_handle: false`` (see
            :func:`osprey.deployment.web_terminals.roster.renders_needing_phoebus_handles`).
            Every terminal of this stack reaches the same Phoebus product over
            host networking, so the implicit ``"active"`` display resolves
            another user's focus. Resolved from disk and passed in for the
            same reason as ``dispatcher_renders``. ``None`` emits no line.
        stop_grace_renders: ``{render: seconds}`` for renders whose terminal
            needs more than compose's default to stop (see
            :func:`osprey.deployment.web_terminals.roster.render_stop_grace`).
            Each such user's service renders ``stop_grace_period``. Resolved
            from disk and passed in for the same reason as
            ``dispatcher_renders``. ``None`` or a ``0`` value emits no line.
        terminal_secrets: ``{username: operator secret}`` as provisioned into
            the deploy ``.env``, resolved from disk and passed in for the same
            reason ``auth_env_digest`` is. Supplying it adds one
            ``nginx/templates/secret-<user>.conf.template`` to the returned
            mapping (see :data:`NGINX_TEMPLATES_OUTPUT_DIR`) for each roster
            user whose location INJECTS one — the only ones an ``include`` ever
            reads (see :func:`_terminal_secret_artifacts`); the three artifacts
            render byte-identically either way. **Only the keys are used.** A value is read solely to refuse an absent one — no
            secret value enters any rendered artifact, which is why the snippet
            is an nginx *template* naming
            :func:`terminal_secret_env_var`'s variable rather than a rendered
            conf holding the secret. ``None`` (the default, and the ``osprey
            scaffold web-terminals render`` path, which has no deploy ``.env``
            to read) emits no snippets at all: the render stays exactly what it
            was before this carrier existed. The per-service variable NAME and
            external origin are threaded on every render regardless — neither is
            a secret, and the compose reference resolves to empty when the
            deploy ``.env`` holds nothing.
        proxy_env_names: The members of :data:`PROXY_ENV_NAMES` that hold a
            value where compose interpolates them, resolved by
            :func:`osprey.deployment.web_terminals.artifacts.proxy_env_names_with_a_value`
            because this function reads no environment. Each becomes two lines
            in the login service's and every terminal's ``environment:``, the
            name and its lowercase twin, both ``${NAME:-}``; a name left out
            renders neither. ``()`` (the default, and the scaffold preview)
            renders none.
        facility_name: The facility's display name: the landing page's title
            and the sign-in page's ``OSPREY_WEB_APP_NAME``. The deploy resolves
            it from the build's facility identity through
            :func:`osprey.deployment.web_terminals.artifacts.resolve_render_inputs`,
            because this function reads no file. ``""`` (the default) emits no
            sign-in name and leaves the landing page its own title.
        shared_titles: Each shared login's title, ``{login name: name:}`` off
            the repo's ``tiers/*.yml``
            (:func:`osprey.deployment.web_terminals.roster.login_titles_in`),
            passed in because this function reads no file. It titles the
            login's landing card, browser tab and sidecar chooser label alike; a
            login it leaves out is titled by its name.
        agent_record_login_digests: The sha256 of each terminal's
            agent-record login file, by identity
            (:func:`osprey.agent_record.credentials.login_digests`), emitted as
            that terminal's
            :data:`~osprey.agent_record.credentials.DIGEST_LABEL` label for
            the reason ``auth_env_digest`` is. ``None``, or an identity
            it leaves out, emits no label; the login file is listed either way.

    Returns:
        Mapping of output-relative-path to rendered content: the three artifacts
        ``docker-compose.web.yml``, ``nginx/nginx.conf`` and
        ``nginx/landing.html``, plus — only when ``terminal_secrets`` is
        supplied — one ``nginx/templates/secret-<user>.conf.template`` per
        roster user whose location injects one. The write seam clears that directory
        first (see
        :func:`clear_nginx_templates_dir`), so a decommissioned user's snippet
        cannot survive a re-render. Plus one ``control_identity/<file>`` per
        file of the control-identity script's catalog closure — the packaged
        :mod:`osprey.deployment.control_identity` source and the helper rows it
        imports beside itself, byte for byte — only when the deployment is
        walled and some card sets a ``control_identity``, i.e. exactly when the
        compose file binds that directory.

    Raises:
        ValueError: If ``modules.web_terminals.nginx_port`` is set to something
            that is not an int (an unset one resolves to the layout's gateway
            slot), if a configured user can't resolve a full port-family set, if
            ``deploy.fqdn`` is missing while the deployment needs an external
            origin — at least one user configured (the host baked into
            ``OSPREY_TERMINAL_LANDING_URL``) or authentication enabled (see
            :func:`_external_origin`), if the ``auth``/``tls`` stanzas are
            incoherent (unknown ``auth.method``, ``tls.enabled`` without a
            cert/key pair, or authentication over cleartext HTTP without
            ``auth.allow_insecure_http``), if
            a roster entry's render reference can't be resolved (see
            :func:`osprey.deployment.web_terminals.roster.resolve_cards`'s
            ``strict`` contract — render always resolves strictly), or if
            ``modules.web_terminals.mcp.topology`` is set to anything other than
            ``per_container_stdio`` (see :func:`_check_mcp_topology`), or if
            the deployment is in registry mode (``image_source`` unset or
            ``registry``) with no ``registry.url``, catalog or not, because
            every terminal image is named under it, or if registry mode's
            ``image_tag`` expands to an empty tag or tag part (see
            :func:`osprey.deployment.web_terminals.roster.image_tag_problem`), or if
            ``terminal_secrets`` is supplied and a roster user has no non-blank
            secret in it, or a roster name is not usable as one snippet filename
            (both :func:`_terminal_secret_artifacts`), or if
            ``auth_env_digest`` is not a sha256 hex digest — the value is
            templated verbatim into compose YAML, so anything but lowercase hex
            is rejected here rather than trusted not to carry YAML structure,
            or if a roster ``control_identity`` is unusable, sits on a shared
            card, or is carried by two different people (see
            :func:`_check_roster_control_identities`).
    """
    if auth_env_digest and not re.fullmatch(r"[0-9a-f]{64}", auth_env_digest):
        raise ValueError("auth_env_digest must be a sha256 hex digest")
    root = as_dict(config)
    registry = as_dict(root.get("registry"))
    web_terminals = as_dict(as_dict(root.get("modules")).get("web_terminals"))
    project_name = resolve_project_name(root)

    _check_mcp_topology(web_terminals)
    if effective_image_source(web_terminals) == "registry" and not configured_registry_url(
        registry
    ):
        raise ValueError(REGISTRY_MODE_MISSING_URL)
    if (problem := image_tag_problem(web_terminals)) is not None:
        raise ValueError(problem)

    resolved_users = resolve_cards(
        web_terminals,
        registry,
        strict=True,
        project_name=project_name,
        shared_titles=shared_titles,
    )
    # The other half of what a roster `role:` says. `resolve_cards` above
    # consumed it into each entry's render (which image, which project); this
    # is the role NAME, which the auth sidecar carries on that user's password
    # session as the privilege the login was granted. Two readings of one key,
    # kept apart on purpose — see `roster_role_by_name`.
    roster_roles = roster_role_by_name(web_terminals)

    # The base every per-user port is derived from: the one the deployment
    # actually resolved, read off the config in hand rather than defaulted, so
    # a deployment on its own block publishes its own ports.
    base_ports = base_ports_from_config(web_terminals, base=resolve_port_base(root))
    channel_catalog_mounts = _channel_catalog_mounts(root)
    record_digests = dict(agent_record_login_digests or {})
    service_names = web_stack_service_names(root)
    settings_admins = sorted(
        entry["name"]
        for entry in resolved_users
        if entry["render"] in (settings_admin_renders or set())
    )
    # The roster's people as a shared login's container lists them, so the web
    # terminal can tell the agent which of them opened the session. Each is
    # keyed by the subject the sidecar forwards for them, which the method
    # decides; a person it forwards nothing for cannot be recognised and is
    # left out. Shared logins are not people and are never listed.
    opener_auth = _auth_tls_context(web_terminals)
    openers = openers_value(
        (identity, entry)
        for entry in resolved_users
        if not is_app_entry(entry) and not entry_is_shared(entry)
        if (
            identity := forwarded_identity_for(
                entry, method=opener_auth["auth_method"], claim=opener_auth["auth_oidc_claim"]
            )
        )
        is not None
    )
    services = []
    for entry in resolved_users:
        not_a_person = is_app_entry(entry) or entry_is_shared(entry)
        user_ports = allocate_ports(base_ports, entry["index"])
        launch_token_env_vars = _launch_token_env_vars(
            entry, launch_token_renders, application_token_renders
        )
        # Bound once because two keys below are anchored on it — the volume's
        # own mount target and the control-context directory nested inside it.
        # Resolving it twice would let one anchor be changed without the other.
        container_agent_data_dir = _container_agent_data_dir(root, entry["container_project_dir"])
        services.append(
            {
                "user": entry["name"],
                "service": service_names.terminals[entry["name"]],
                "image": entry["image"],
                "project": entry["project"],
                "container_project_dir": entry["container_project_dir"],
                # Where this user's agent-data volume mounts INSIDE the
                # container, resolved from the same key the process inside it
                # resolves its own agent-data root from.
                # Read from `agent_data.base_dir` through the shared helper
                # rather than spelled as a literal here, because the container
                # resolves its own agent-data root from that key
                # (workspace.resolve_agent_data_root, anchored on the config's
                # project_root, which in-container is container_project_dir).
                # A literal here silently decouples the two: the volume mounts
                # at one path while memory, sessions and artifacts are written
                # to another, which is a plain directory in the container's
                # writable layer — so every user's data is discarded the next
                # time the container is recreated, with nothing to see at
                # mount time or in any log.
                "container_agent_data_dir": container_agent_data_dir,
                # The template consumes this finished name at both of its
                # sites, the service's mount and the top-level `volumes:` key,
                # so the two cannot be spelled apart; the name is live state on
                # every deployed host.
                "claude_config_volume": f"{entry['name']}{CLAUDE_CONFIG_VOLUME_SUFFIX}",
                # The transcripts volume nested over it, consumed the same way.
                "claude_projects_volume": f"{entry['name']}{CLAUDE_PROJECTS_VOLUME_SUFFIX}",
                # The render's own mounts, then the build's channel catalog
                # (one file, the same for every user; absent when not staged).
                "extra_mounts": [*entry["extra_mounts"], *channel_catalog_mounts],
                # This user's identity, and the spool and state binds that give
                # it somewhere to write: `spool_mount_source`,
                # `container_spool_dir`, `state_mount_source`,
                # `container_state_dir`. All are derived from the SAME name —
                # the roster username — so the identity a container stamps on
                # its records and the subdirectories it writes them into cannot
                # name different users. A writer whose path and whose stamped
                # identity disagree is an audit trail that attributes one user's
                # actions to another, which is worse than none.
                "audit_identity": entry["name"],
                **_zone_mounts(entry["container_project_dir"], entry["name"]),
                # This user's agent-record login file, and the digest that
                # recreates the terminal when it is minted anew. A terminal's
                # login is its identity, so the file is named from the same
                # roster name as everything above.
                "agent_record_login_file": agent_record_credentials.login_file(entry["name"]),
                "agent_record_login_digest": record_digests.get(entry["name"]),
                # This login's binds of the settings-change request store.
                "settings_changes_mounts": _settings_changes_mounts(
                    entry["name"], entry["name"] in settings_admins
                ),
                # An admin's read-only bind of its own live-switch directory,
                # and where its terminal reads it; neither for any other login.
                "live_switches_mounts": _live_switches_mounts(
                    entry["name"], entry["name"] in settings_admins
                ),
                "live_switches_dir": (
                    LIVE_SWITCHES_CONTAINER_DIR if entry["name"] in settings_admins else None
                ),
                # The two ends of this user's control-context bind, derived here
                # for the same reason the spool and state pairs above are: they are one
                # fact — the directory this terminal writes the record that
                # says whether it has narrowed its writes to one machine — and
                # the template consumes both finished, so the path it mounts
                # and the path it names in OSPREY_CONTROL_CONTEXT_DIR cannot be
                # spelled apart. Both from the SAME roster name, so the record
                # a container writes is the one the readers look up for it.
                "control_context_mount_source": _control_context_mount_source(root, entry["name"]),
                "container_control_context_dir": _container_control_context_dir(
                    container_agent_data_dir, entry["name"]
                ),
                # Optional per-user window/tab title -> OSPREY_WEB_APP_NAME. None
                # (the common case: resolve_cards omits the key unless a
                # non-empty string was set) leaves the template's `{% if
                # svc.display_name %}` guard false, so no env line is emitted and
                # the app falls back to config web.app_name.
                "display_name": entry.get("display_name"),
                # The person this terminal runs for -> OSPREY_TERMINAL_PERSON,
                # which the panels-context hook names to the agent at session
                # start. A run-time fact, because several logins of one tier
                # share one image. The roster `display_name`, else the login
                # name. None for a card that is not one person's — a shared
                # app, or an entry whose `access` admits others. A shared
                # login's sessions are told who started them from `openers`
                # below instead.
                "person": None if not_a_person else entry.get("display_name") or entry["name"],
                # The roster `description`, one line on who that person is ->
                # OSPREY_TERMINAL_DESCRIPTION, which the hook adds to the same
                # line. None beside a None person, and when the roster sets none.
                "description": (
                    None if not_a_person else (entry.get("description") or "").strip() or None
                ),
                # A shared login's table of the people who may have opened it ->
                # OSPREY_TERMINAL_OPENERS; None on a person's own card and on an
                # app, which leaves the template's guard false.
                "openers": (
                    openers if entry_is_shared(entry) and not is_app_entry(entry) else None
                ),
                # Optional per-user default theme -> OSPREY_WEB_THEME. Same
                # shape as display_name above: absent (the common case) leaves
                # the template's `{% if svc.theme %}` guard false, so no env
                # line is emitted and the app falls back to config web.theme.
                "theme": entry.get("theme"),
                # Optional per-user onboarding-tour invite policy ->
                # OSPREY_WEB_TOUR. Same shape again: absent leaves the
                # template's `{% if svc.tour %}` guard false and the app
                # falls back to config web.tour.
                "tour": entry.get("tour"),
                # Optional per-user OIDC identity -> the auth sidecar's
                # OSPREY_AUTH_OIDC_SUBJECT_<SUFFIX>. Same shape again: absent
                # leaves the compose template's `{% if svc.oidc_subject %}`
                # guard false. Without this passthrough an `oidc` deployment
                # would render no subject mapping at all and every IdP identity
                # would be unmappable.
                "oidc_subject": entry.get("oidc_subject"),
                # Optional name the control system sees this card write as ->
                # OSPREY_CONTROL_IDENTITY. Same absent-means-absent shape as
                # `oidc_subject`: no identity leaves the template's guard false
                # and the container keeps its image account name.
                "control_identity": entry.get("control_identity"),
                # This user's static role -> the auth sidecar's
                # OSPREY_AUTH_ROSTER_ROLE_<SUFFIX>, which is the privilege a
                # PASSWORD login is minted with (under `oidc` the ID token
                # decides the privilege and this is the cross-check it must
                # agree with, so the template emits the family under both
                # methods). Same
                # absent-means-absent shape as `oidc_subject`: no role leaves
                # the template's `{% if svc.role %}` guard false and the sidecar
                # resolves "" — no privileges — for that user.
                #
                # Read off the ROSTER rather than off `entry`, because the
                # resolved entry deliberately carries no role: `resolve_cards`
                # turns `role:` into a render and stops there, which is what
                # keeps a role-only roster resolving field for field like the
                # `tier:`-pinned roster it stands for.
                "role": roster_roles.get(entry["name"]),
                # Whether this entry is a shared card: whether its `access`
                # admits anyone beyond the one user it belongs to — the whole
                # roster under `any`, or the identities a `user:`/`domain:`
                # list names. A BOOL, and the only thing the template asks of
                # it (the value those principals travel as is `access_value`
                # below). Read through the shared predicate rather than off the
                # raw key so the sidecar's env line and credential provisioning
                # can never disagree about which cards are shared. With auth
                # off the template never consults it.
                "shared": entry_is_shared(entry),
                # The same answer as a VALUE: what `access_env` carries to the
                # sidecar. Resolved and spelled here, through the one parser and
                # the one speller, so the set the sidecar admits on is the set
                # this roster authored — a render that emitted a fixed token
                # would hand a `domain:` card to the whole roster. Empty for an
                # owner-only entry, and the template then emits no line at all.
                "access_value": access_wire_value(
                    expand_tier_principals(
                        resolve_access_principals(entry),
                        resolved_users,
                        # Bare card names are spelled as the identity
                        # the sidecar forwards, which the method decides.
                        method=(access_auth := _auth_tls_context(web_terminals))["auth_method"],
                        claim=access_auth["auth_oidc_claim"],
                    )
                ),
                # The env-var name that subject is emitted under, resolved HERE
                # through env_var_suffix() — the single definition of the
                # username->env-var mapping, shared with credential
                # provisioning, the sidecar's own lookup and lint. The template
                # emits this verbatim rather than re-deriving `upper|replace`,
                # which would be a second copy of the mapping free to drift from
                # the one that keys the password hashes.
                "oidc_subject_env": f"OSPREY_AUTH_OIDC_SUBJECT_{env_var_suffix(entry['name'])}",
                # The env-var name that role travels under, resolved HERE for
                # exactly the reason `oidc_subject_env` is: one definition of
                # the username->env-var mapping, so this user's role, password
                # hash and mapped IdP subject cannot be keyed three ways.
                #
                # The stem is spelled here rather than imported from the module
                # that reads it back
                # (:data:`osprey.services.auth_sidecar.routes.recheck.ENV_ROSTER_ROLE_PREFIX`):
                # that module imports FastAPI, and dragging a running service's
                # dependencies into the deployment renderer's import closure to
                # share a string is the worse trade. The spelling is pinned
                # instead by a round-trip test that imports the sidecar's
                # constant in tests/deployment/web_terminals/test_sidecar_role_env.py,
                # which is this repo's convention wherever an import would be a
                # cycle or a weight.
                #
                # NOTE the `ROSTER_` infix: `OSPREY_AUTH_ROLE_CLAIM` and
                # `OSPREY_AUTH_ROLE_MAP` already exist and mean the deployment's
                # OIDC group binding, so a roster user named `claim` or `map`
                # would otherwise have read that binding as their own role.
                "role_env": f"OSPREY_AUTH_ROSTER_ROLE_{env_var_suffix(entry['name'])}",
                # The env-var name the shared-card marker travels under,
                # resolved HERE for exactly the reason `role_env` is: one
                # definition of the username->env-var mapping (never a
                # template-side `upper|replace`), so this user's access
                # marker, role, password hash and mapped IdP subject cannot
                # be keyed four ways. The `ROSTER_` infix follows the role
                # precedent above: OSPREY_AUTH_ROSTER_* is the per-entry
                # table, kept clear of the deployment-wide OSPREY_AUTH_*
                # knobs a short username could otherwise collide with.
                "access_env": f"OSPREY_AUTH_ROSTER_ACCESS_{env_var_suffix(entry['name'])}",
                # The title the sidecar's chooser lists this card under ->
                # OSPREY_AUTH_ROSTER_LABEL_<SUFFIX>. Only a shared app card
                # carries one (the app's `name:`, which is also its tab title
                # above); a person's card is listed under its roster name, so
                # it emits no line. The name is resolved here through the
                # prefix both ends import from roster_env.
                "card_label": entry.get("display_name") if is_app_entry(entry) else None,
                "label_env": f"{ROSTER_LABEL_VAR_PREFIX}{env_var_suffix(entry['name'])}",
                # The env-var NAME this user's operator secret travels in — the
                # credential nginx injects as a request header and the app
                # authenticates every request against. A name, never a value:
                # the compose service references it as
                # `${OSPREY_TERMINAL_SECRET_<SUFFIX>:-}` so the secret is
                # interpolated at container-create time from the deploy .env,
                # and nginx substitutes the same variable into this user's
                # snippet at start. Resolved HERE through the shared
                # terminal_secret_env_var(), for the same reason
                # `oidc_subject_env` is: a template-side `upper|replace` would
                # be a second copy of the mapping, free to drift from the one
                # the secret was minted under.
                "terminal_secret_env": terminal_secret_env_var(entry["name"]),
                # The name of the ONE cookie this user's app reads, resolved
                # HERE through the app's own
                # :func:`~osprey.interfaces.common_middleware.session_cookie_name`
                # so the perimeter and the app cannot disagree about it. nginx
                # forwards this cookie and nothing else on the locations where it
                # injects no operator secret: one cookie jar serves the whole
                # origin, so the browser's raw `Cookie` header names every other
                # terminal (and, with auth on, the sidecar's own session) that
                # browser has unlocked — and these containers run
                # agent-generated code.
                "session_cookie": _session_cookie_name(user_ports["web"]),
                **user_ports,
                # One env line per companion family, derived from the web-server
                # registry (PANEL_ENV_VARS) so a newly registered companion is
                # multi-user-wired without touching this module or the template.
                # The "web" family is not in this list — the template exports
                # its OSPREY_TERMINAL_WEB_PORT/OSPREY_WEB_PORT pair explicitly.
                "panel_env": [
                    {"name": env_var, "port": user_ports[family]}
                    for family, env_var in PANEL_ENV_VARS.items()
                ],
                # Whether this user's container gets the event dispatcher's
                # bearer (see the `dispatcher_renders` arg).
                "wants_dispatcher": entry["render"] in (dispatcher_renders or set()),
                # Whether this user's container gets the ARIEL Postgres password
                # (see the `ariel_renders` arg).
                "wants_ariel_db": entry["render"] in (ariel_renders or set()),
                # Which plan lanes' launch tokens this user's container gets
                # (see the `launch_token_renders` arg), and whether it gets any
                # at all. Both derived from the one list, so the template's gate
                # cannot disagree with what it would emit inside it.
                "wants_launch_token": bool(launch_token_env_vars),
                "launch_token_env_vars": launch_token_env_vars,
                # Whether this user's container gets the graph store's Neo4j
                # password (see the `graphdb_renders` arg).
                "wants_graphdb": entry["render"] in (graphdb_renders or set()),
                # The NAMES of the variables this user's archiver connector
                # authenticates with (see the `archiver_credential_renders`
                # arg), or an empty tuple for no grant.
                "archiver_credential_envs": (archiver_credential_renders or {}).get(
                    entry["render"], ()
                ),
                # The host CA files this user's archiver block names under
                # `tls.ca_bundle` (see the `archiver_ca_bundle_renders` arg),
                # each mounted read-only at the same path, or () for none.
                # and the ones its channel directory blocks name (see the
                # `channel_directory_ca_bundle_renders` arg); one mount per file.
                "ca_bundle_mounts": tuple(
                    dict.fromkeys(
                        (
                            *(archiver_ca_bundle_renders or {}).get(entry["render"], ()),
                            *(channel_directory_ca_bundle_renders or {}).get(entry["render"], ()),
                        )
                    )
                ),
                # The NAMES of the variables this user's channel directory services
                # authenticate with (see the `channel_directory_credential_renders`
                # arg), without any the archiver lines above already carry.
                "channel_directory_credential_envs": tuple(
                    name
                    for name in (channel_directory_credential_renders or {}).get(
                        entry["render"], ()
                    )
                    if name not in (archiver_credential_renders or {}).get(entry["render"], ())
                ),
                # Where the deployment's knowledge bundle mounts inside THIS
                # user's container, or None when the user is not entitled or the
                # deployment configures no bundle. One key rather than a
                # boolean + a shared path: renders differ in
                # container_project_dir, so the target is per service and the
                # template must not be able to emit a mount without one.
                "container_bundle_dir": (
                    _container_bundle_dir(root, entry["container_project_dir"])
                    if entry["render"] in (facility_bundle_renders or set())
                    else None
                ),
                # Where the deployment's ARIEL qmd mirror mounts inside THIS
                # user's container, or None when the user is not entitled or
                # the deployment writes no mirror. Same shape and same reason
                # as container_bundle_dir: per service, and the template
                # cannot emit the mount without a target.
                "container_mirror_dir": (
                    _container_mirror_dir(root, entry["container_project_dir"])
                    if entry["render"] in (ariel_mirror_renders or set())
                    else None
                ),
                # The declared screen sets, bound read-only into THIS user's
                # screen library when its project shows the screen viewer. Per
                # service for the bundle's reason: the library sits under the
                # render's own container_project_dir.
                "screen_set_mounts": (
                    canopy_screen_set_mounts(root, entry["container_project_dir"])
                    if entry["render"] in (canopy_renders or set())
                    else []
                ),
                # Whether this user's container carries PHOEBUS_REQUIRE_HANDLE=1,
                # which makes the Phoebus MCP server refuse the implicit
                # "active" display. Not a credential: a switch the Phoebus MCP
                # server reads from the environment it inherits.
                "phoebus_require_handle": entry["render"] in (phoebus_handle_renders or set()),
                # Seconds between the stop signal and the kill (compose
                # `stop_grace_period`): the slowest sidecar its project shows
                # plus the terminal's own stop, when that exceeds compose's
                # default. 0 emits no line.
                "stop_grace_s": (stop_grace_renders or {}).get(entry["render"], 0),
            }
        )

    # Resolved, not required: an unset `nginx_port` is nginx on the gateway
    # slot of this deployment's block, derived from the base above rather than
    # demanded of the author (see `resolve_nginx_port`). Only a value that is
    # present and is not a port number refuses.
    nginx_port = resolve_nginx_port(root)

    image_source = effective_image_source(web_terminals)

    auth_tls_ctx = _auth_tls_context(web_terminals, base=resolve_port_base(root))
    if auth_tls_ctx["tls_enabled"] and not (auth_tls_ctx["tls_cert"] and auth_tls_ctx["tls_key"]):
        raise ValueError(
            "modules.web_terminals.tls.enabled is true but tls.cert/tls.key are not both "
            f"set — the gated `listen {auth_tls_ctx['tls_port']} ssl` seam needs both "
            "paths to emit a coherent ssl_certificate/ssl_certificate_key pair"
        )
    _check_tls_host_cert_dir(auth_tls_ctx)
    if (
        auth_tls_ctx["sidecar_active"]
        and not auth_tls_ctx["tls_enabled"]
        and not auth_tls_ctx["auth_allow_insecure_http"]
    ):
        raise ValueError(
            f"modules.web_terminals.auth.method is {auth_tls_ctx['auth_method']!r} but "
            "tls.enabled is false — session cookies would cross the network in "
            "cleartext, so login is refused rather than rendered insecurely. Enable "
            "tls, or set auth.allow_insecure_http: true to accept that risk (only "
            "sensible behind a TLS-terminating proxy or on an isolated network)"
        )
    # Charset FIRST, then the audit gate. Both refuse an out-of-charset name and
    # both are right about it, but they explain it differently and only one of
    # them applies in both postures: with a login wall the name is the
    # authorization identity (the nginx location key, the `?user=` value), which
    # is the more urgent thing to say, so that gate gets first refusal; without
    # a sidecar it returns and the audit gate refuses the same name as a
    # directory. Reversing these two would leave the charset gate unreachable.
    _check_roster_charset(services, auth_tls_ctx)
    _check_roster_audit_identities(services, deployed_app_audit_identities(config))
    _check_roster_env_var_collisions(services, auth_tls_ctx)
    _check_roster_control_identities(
        authored_people(web_terminals), claim=auth_tls_ctx["auth_oidc_claim"] or ""
    )
    # Parsed on every render, authenticated or not: `roles:` binds privileges
    # through the roster in every posture, and an incoherent stanza must stop
    # the deployment rather than render artifacts that bind the wrong ones.
    authorization_ctx = _authorization_context(web_terminals)
    # Refused here, before any artifact is written: failed logins are slowed by
    # these settings, so a value the throttle cannot be built with never
    # renders as a quiet fall-back.
    auth_throttle = _auth_throttle_context(web_terminals)

    # Built (and refused) ahead of the Jinja pass so a roster user with no
    # operator secret stops the render before any artifact exists, rather than
    # after three of them have been produced.
    # Keyed on `inject_secret`, exactly as nginx.conf.j2 keys the `include`
    # that reads the snippet. The two predicates must never move apart: a
    # snippet nobody includes is a plaintext secret in the container for no
    # reader, and an include with no snippet stops nginx at start.
    secret_templates = (
        _terminal_secret_artifacts(
            services, terminal_secrets, inject_secret=auth_tls_ctx["inject_secret"]
        )
        if terminal_secrets is not None
        else {}
    )

    tls_enabled = auth_tls_ctx["tls_enabled"]
    tls_port = auth_tls_ctx["tls_port"]
    # The one origin every absolute URL in this deployment is built from (see
    # _external_origin). Derived only when something actually needs it: a
    # roster-less config with no sidecar has no absolute URL to build, and must
    # keep rendering without a deploy.fqdn.
    external_origin = (
        _external_origin(root, nginx_port, tls_enabled=tls_enabled, tls_port=tls_port)
        if services or auth_tls_ctx["sidecar_active"]
        else ""
    )
    landing_url = (
        _landing_url(root, nginx_port, tls_enabled=tls_enabled, tls_port=tls_port)
        if services
        else ""
    )

    # Every service is told the deployment's external origin, because the app
    # inside each container checks a mutating request's `Origin` against it —
    # the CSRF half of the carrier. One deployment-wide value rather than a
    # per-service one: there is exactly one origin (see _external_origin), and a
    # service that believed in a different one would reject the very links the
    # landing page hands out. It is derived here rather than deferred to nginx's
    # per-request `$host` because a container reads its environment once, at
    # start — and because `$host` carries no port, so a deployment behind a
    # non-443 plain-HTTP nginx would check against an origin no browser sends.
    for service in services:
        service["external_origin"] = external_origin

    # The bundle's host path AS CONFIGURED. Read here rather than inside the
    # per-service loop: every entitled user mounts the same one directory, and
    # only the target differs per render.
    raw_bundle_path = as_dict(root.get("facility_knowledge")).get("bundle_path")
    bundle_path = raw_bundle_path.strip() if isinstance(raw_bundle_path, str) else ""
    mirror_path = configured_ariel_mirror_path(root)

    # The open posture, and the deployment's own web ports, stamped onto every
    # per-user container so the code an agent runs inside one can be told which
    # ports it must not open a connection to. Both are derived HERE, from the
    # roster this render already resolved: a process inside the container could
    # not re-derive the set (it knows its own port and nothing about its
    # neighbours), and a sandbox that derived its own deny-list could equally
    # derive an empty one.
    #
    # `open` is the ONE posture that needs it. There the perimeter is nginx —
    # it injects each user's operator secret on every proxied location, so
    # anything that reaches nginx from the deploy host is already authenticated
    # as whoever that location belongs to. Under `token`/`password`/`oidc` a
    # caller still has to present a credential the sandbox does not hold, so
    # there is nothing to deny and no stamp is emitted at all.
    #
    # The set is the nginx port plus every roster user's WEB port: the terminals
    # and the front door, which is exactly what the injected secret opens.
    # Companion panel families (artifact, ariel, ...) are deliberately NOT in
    # it — they are not what nginx grants; the in-container panel proxy
    # addresses them legitimately, and none of them fronts a terminal, an agent
    # session, or an approval prompt, which is what this deny-list guards.
    perimeter_open = auth_tls_ctx["open_perimeter"]
    # The TLS seam's listener (`tls.port`, default `TLS_LISTEN_PORT`) joins the
    # set only when `tls.enabled` is on. There nginx.conf.j2 renders that port's
    # `listen ... ssl` as the SOLE content server and demotes `nginx_port` to a
    # redirect — so a list carrying only `nginx_port` would name the door that
    # redirects and miss the one that serves. The parsed port is used rather
    # than the constant, because a deployment on a non-default TLS port would
    # otherwise deny 443 (which serves nothing) and leave its real content
    # listener reachable from inside a container. `nginx_port` stays in either
    # way: the redirect listener still accepts the connection, and the redirect
    # it answers with is the map to everything else.
    #
    # Sorted and de-duplicated, so the rendered line is a function of the
    # roster and not of dict iteration order — this file is diffed between
    # deploys.
    perimeter_deny_ports = sorted(
        {
            nginx_port,
            *([tls_port] if tls_enabled else []),
            *(service["web"] for service in services),
        }
    )

    compose_ctx = {
        "project_name": project_name,
        "proxy_service": service_names.proxy,
        "auth_service": service_names.auth,
        "registry_url": registry.get("url") or "",
        "image_source": image_source,
        "services": services,
        "nginx_port": nginx_port,
        "landing_url": landing_url,
        "facility_timezone": as_dict(root.get("system")).get("timezone") or "UTC",
        # The navigation-only perimeter stamp (see the derivation above).
        # `open_perimeter` is the ONE gate the template reads for it, rather
        # than the template re-combining `inject_secret`/`sidecar_active`
        # itself: the posture is interpreted once, in `_auth_tls_context`,
        # exactly as the method name is.
        "perimeter_open": perimeter_open,
        # Rendered as the comma-separated literal the container reads back.
        # Joined HERE so the template holds no list formatting and the
        # separator the parser splits on is spelled in one place.
        "perimeter_deny_ports": ",".join(str(port) for port in perimeter_deny_ports),
        "bind_host": _LOOPBACK_BIND_HOST,
        # Read defensively (as everywhere else in this module). An absent/blank
        # value renders the public tag, moved onto the site's Docker Hub mirror
        # when ``images.base_registry`` declares one; a named image is rendered
        # as named.
        "nginx_image": web_terminals.get("nginx_image")
        or upstream_image("nginx", resolve_base_registry(root)),
        # The auth sidecar's service (image, listen port, session lifetime, the
        # env-var names its OIDC credentials arrive under) is rendered from the
        # same parsed stanza the nginx seam reads, so the two ends of the
        # auth_request contract can't drift apart.
        "external_origin": external_origin,
        # Empty string (not None) when no digest was supplied, so the template
        # can gate the label block on plain truthiness.
        "auth_env_digest": auth_env_digest or "",
        "auth_env_digest_label": AUTH_ENV_DIGEST_LABEL,
        # The history page's carriers into the sidecar, as `KEY=value` lines.
        # Inline environment, not `.env.auth`: they are configuration, never a
        # secret, and a changed line is a changed service definition, which
        # recreates the sidecar on the next `osprey up` under every compose
        # implementation. Empty unless the page is deployed.
        "history_carriers": history_carriers(config),
        # The nginx service reads the history page's gate secret from this
        # file, and carries the digest label that recreates it when the file
        # is minted anew. Empty unless the page is deployed, because the file
        # exists only then and compose refuses an `env_file` that does not.
        "nginx_history_gate_file": (
            agent_record_credentials.HISTORY_GATE_FILE if history_page_deployed(config) else ""
        ),
        "nginx_cred_digest_env": agent_record_credentials.digest_env_name(
            agent_record_credentials.PROXY_SERVICE
        ),
        # Where a terminal reaches the agent record: terminals share the
        # host's network namespace, so the API's loopback publish.
        "agent_record_url": (
            f"http://127.0.0.1:{parse_agent_record_block(root, base=resolve_port_base(root)).port}"
        ),
        "agent_record_digest_label": agent_record_credentials.DIGEST_LABEL,
        # The variable name this overlay ASSIGNS the per-owner control-context
        # directory to, handed to the template rather than spelled there: the
        # readers resolve their state directory through this same constant, and
        # a name the assignment side spells for itself is a bind whose two ends
        # agree until one of them is renamed -- after which the terminal writes
        # a record nothing looks for, and a missing record reads as "nothing
        # narrowed".
        "control_context_dir_env": CONTROL_CONTEXT_DIR_ENV_VAR,
        # Where the staged identity directory is bound INSIDE the container,
        # and the script's path within it, handed to the template from the
        # module's own constants: the bind target and the path the entrypoint
        # runs must agree, so neither is spelled in the template.
        "control_identity_container_path": CONTROL_IDENTITY_CONTAINER_PATH,
        "control_identity_container_dir": CONTROL_IDENTITY_CONTAINER_DIR,
        # Which CHECKOUT this stack belongs to, baked into every container and
        # volume label the template emits. Derived through the same helper the
        # services stack renders from, so one deployment cannot end up with two
        # identities depending on which of its two compose files is read.
        "repo_id": repo_identity(resolve_repo_root(config)),
        # The ONE host directory every entitled user's bundle mount reads from —
        # the deployment's bundle, not a per-user copy. That is what makes the
        # corpus shared: a concept alice drafts is the same file bob's container
        # and the qmd sidecar see. Empty string (not None) when the deployment
        # configures no bundle, so the template gates on plain truthiness.
        #
        # Spelled through the shared bind-source rule, with no repo root to
        # resolve against because this function reads no filesystem: a relative
        # `bundle_path` becomes `./<path>` (resolved by compose against the
        # pinned project directory, which IS the repo root) and an absolute one
        # is emitted verbatim.
        "facility_bundle_source": (repo_relative_mount_source(bundle_path) if bundle_path else ""),
        # The group every entitled container joins, so the shared mode on that
        # directory actually reaches it. Emitted as a STRING: compose's
        # `group_add` accepts group names as well as numeric ids, and quoting
        # keeps a numeric one from being read as anything else.
        "facility_bundle_gid": str(facility_bundle_gid) if facility_bundle_gid is not None else "",
        # What the login page wears. The sidecar sits one hop before the
        # terminals and had no way to know either, so it fell back to the
        # framework palette and the bare OSPREY wordmark while everything
        # behind it carried the deployment's own. The THEME ID travels here,
        # never rendered CSS: palettes have exactly one producer
        # (design_system.theme_config), and the sidecar resolves the id through
        # it the same way the landing page does. Both are emitted
        # unconditionally and gated in the template, so an unset value emits no
        # env line and the page keeps its built-in fallbacks.
        "web_theme": str(as_dict(root.get("web")).get("theme") or ""),
        "web_app_name": facility_name,
        # The proxy names that hold a value, in the order PROXY_ENV_NAMES
        # spells them, so the render does not depend on the caller's order.
        "proxy_env_names": tuple(name for name in PROXY_ENV_NAMES if name in proxy_env_names),
        "auth_audit_identity": AUTH_SIDECAR_AUDIT_IDENTITY,
        # The sidecar's spool and state binds: `auth_spool_mount_source`,
        # `auth_container_spool_dir`, `auth_state_mount_source`,
        # `auth_container_state_dir`.
        **{
            f"auth_{key}": value
            for key, value in _zone_mounts(
                _AUTH_SIDECAR_CONTAINER_ROOT, AUTH_SIDECAR_AUDIT_IDENTITY
            ).items()
        },
        # The parsed authorization tables (see `_authorization_context`).
        # Emitted unconditionally, like every other key here; a deployment
        # that declares no roles carries the inert empty ones.
        **authorization_ctx,
        # The authored login-throttle parameters only (see
        # `_auth_throttle_context`); an unset key emits no env line.
        "auth_throttle": auth_throttle,
        # The ONE host directory every entitled user's mirror mount writes into
        # — the deployment's mirror, the same one the qmd sidecar indexes and
        # the host exporter fills — spelled through the same bind-source rule
        # as the bundle above and for the same reasons. Empty string when the
        # deployment writes no mirror.
        "ariel_mirror_source": (
            repo_relative_mount_source(mirror_path) if mirror_path is not None else ""
        ),
        "ariel_mirror_gid": str(ariel_mirror_gid) if ariel_mirror_gid is not None else "",
        # The ONE host directory every container that runs the composite appends
        # its model logs to, mounted into each terminal whenever the deployment
        # configures a simulated target. Empty string otherwise, so the
        # template gates on plain truthiness.
        "simulator_log_source": (
            repo_relative_mount_source(SIMULATOR_LOG_DIR_RELPATH)
            if simulated_target_configured(root)
            else ""
        ),
        "simulator_log_relpath": SIMULATOR_LOG_DIR_RELPATH,
        # The ONE host directory guarded runs keep their per-target locks in,
        # mounted into every terminal: each runs the agent, and a run in any
        # of them has to contend for the same lock.
        "guarded_run_source": repo_relative_mount_source(guarded_run_relpath()),
        # The ONE host directory the screen viewer's saved value sets live in,
        # mounted into every terminal: a set saved on one console is the set
        # a restore on another reads.
        "value_sets_source": repo_relative_mount_source(canopy_value_sets_relpath()),
        "value_sets_relpath": canopy_value_sets_relpath(),
        "value_sets_env": VALUE_SETS_DIR_ENV_VAR,
        # The holders' requests for a program's write authorization, bound
        # READ-ONLY into every terminal.
        "write_requests_source": repo_relative_mount_source(write_requests_relpath()),
        "write_requests_container_dir": WRITE_REQUESTS_CONTAINER_DIR,
        "write_requests_env": REQUESTS_DIR_ENV_VAR,
        # The holders' whole ledger directory, READ-ONLY: their self-issued
        # grants, which an approval here must not overlap and the chip lists,
        # and the ledgers that count every grant's steps and lease.
        "write_ledger_view_source": repo_relative_mount_source(write_ledger_relpath()),
        "write_ledger_view_container_dir": WRITE_LEDGER_VIEW_CONTAINER_DIR,
        "write_ledger_view_env": LEDGER_VIEW_DIR_ENV_VAR,
        # The settings-change request store's root as every terminal sees it,
        # and the deployment's settings admins, named to every terminal alike.
        "settings_changes_env": STORE_ROOT_ENV,
        "settings_changes_container_dir": SETTINGS_CHANGES_CONTAINER_DIR,
        "settings_admins_env": ADMINS_ENV,
        "settings_admins": ",".join(settings_admins),
        # The variable naming an admin terminal's own live-switch directory.
        "live_switches_env": LIVE_SWITCHES_ENV,
        **auth_tls_ctx,
        # After the spread: the sidecar's image depends on registry.url and the
        # project name, which the auth stanza alone does not carry.
        "auth_image": resolve_auth_image(web_terminals, registry, project_name),
    }

    from osprey.interfaces.common_middleware import URL_MOUNT_ROOT

    theme_blocks = _landing_theme_blocks(root)
    nginx_ctx = {
        "nginx_port": nginx_port,
        "services": services,
        "bind_host": _LOOPBACK_BIND_HOST,
        "external_origin": external_origin,
        # The name the content server claims; every other name is redirected to
        # `external_origin`. Empty when there is no origin, and then one server
        # answers every name.
        "origin_host": origin_host(external_origin) if external_origin else "",
        # The pattern form is escaped because the return-to allowlist map embeds
        # the root inside a PCRE; the locations take it literally.
        "url_mount_root": URL_MOUNT_ROOT,
        "url_mount_root_pattern": re.escape(URL_MOUNT_ROOT),
        # The terminal-starting page nginx answers with wears the landing
        # page's palette.
        "theme_blocks": theme_blocks,
        **auth_tls_ctx,
        **_history_origin_context(root),
        **_history_location_context(root, external_origin),
    }
    landing_cfg = as_dict(web_terminals.get("landing"))
    # Which users reach their terminal by opening a `?token=` URL rather than by
    # signing in — the auth posture, per user, that the landing cards carry.
    # Derived by the ONE function that answers that question, the same one
    # `osprey users login-url` refuses on the complement of, so the page and the
    # CLI cannot end up disagreeing about who has a login. Resolved once for the
    # whole roster here and threaded down as a name set, because the answer is a
    # property of the deployment's posture, not of the card being built.
    #
    # Imported function-locally: deploy_summary reaches back into this module
    # for `_auth_tls_context` (function-locally, for the same reason), so a
    # module-level import here would close that loop.
    from osprey.deployment.deploy_summary import token_login_users

    # Imported function-locally: the route module loads the sidecar's web
    # framework, which a render has no other use for.
    from osprey.services.auth_sidecar.routes.entry import ENTRY_PATH

    token_login_names = frozenset(token_login_users(root))
    landing_ctx = {
        "facility_name": facility_name,
        "groups": _build_groups(
            landing_cfg, resolved_users, token_login_names, sign_in_url=ENTRY_PATH
        ),
        "theme_blocks": theme_blocks,
        "favicon": favicon_data_uri(),
        "notices": _build_notices(landing_cfg, root),
        "footer": _landing_footer(landing_cfg),
    }

    # `landing.visibility: signed_in` moves the page behind the sidecar, which
    # renders it from this same context per request and marks the cards the
    # session does not open. Only where a sidecar runs: the lint refuses the
    # value under any other method, and this keeps a render that skipped the
    # lint from pointing nginx at a sidecar that does not exist.
    landing_signed_in = (
        landing_cfg.get("visibility") == LANDING_SIGNED_IN and auth_tls_ctx["sidecar_active"]
    )
    compose_ctx["landing_signed_in"] = landing_signed_in
    compose_ctx["landing_context_container_path"] = LANDING_CONTEXT_CONTAINER_PATH
    nginx_ctx["landing_signed_in"] = landing_signed_in
    landing_context: dict[str, str] = {}
    if landing_signed_in:
        landing_context[_LANDING_CONTEXT_OUTPUT] = _landing_context_json(
            landing_ctx, resolved_users
        )

    template_dir = files("osprey").joinpath(_TEMPLATE_PACKAGE_PATH)
    with as_file(template_dir) as template_path:
        # The templates root after this directory, so the compose template
        # imports the shared service partials by the path the service
        # templates use (`services/_ca_bundles.j2`).
        search_path = [str(template_path), str(template_path.parents[1])]
        # Compose + nginx emit YAML/conf, not HTML — autoescape=False, matching
        # compose_generator.py's own Jinja2 convention. Landing emits HTML and is
        # rendered with autoescape=True; landing.html.j2 also `|e`-escapes every
        # interpolation itself as defense-in-depth.
        conf_env = Environment(loader=FileSystemLoader(search_path), autoescape=False)
        html_env = Environment(loader=FileSystemLoader(search_path), autoescape=True)

        rendered_compose = conf_env.get_template(_COMPOSE_TEMPLATE).render(**compose_ctx)
        rendered_nginx = conf_env.get_template(_NGINX_TEMPLATE).render(**nginx_ctx)
        rendered_landing = html_env.get_template(_LANDING_TEMPLATE).render(**landing_ctx)

    # The source of the identity script's directory bind, written beside the
    # compose file whenever the template emits that bind — the same predicate,
    # so a card never mounts a missing directory (which the runtime would create
    # empty) and a deployment with no identity stages nothing. The script and
    # its catalog closure, byte-equal to their sources, exactly as the
    # build-context stager copies them.
    identity_module: dict[str, str] = {}
    if auth_tls_ctx["walled"] and any(svc.get("control_identity") for svc in services):
        from osprey.agent_runner.build_artifacts import BuildArtifactCatalog
        from osprey.cli.templates.manager import TemplateManager

        beside = BuildArtifactCatalog.default().files_beside(
            "control-identity", TemplateManager().template_root
        )
        for filename, source in sorted(beside.items()):
            identity_module[f"{_CONTROL_IDENTITY_DIR}/{filename}"] = source.read_text(
                encoding="utf-8"
            )

    return {
        _COMPOSE_OUTPUT: rendered_compose,
        _NGINX_OUTPUT: rendered_nginx,
        _LANDING_OUTPUT: rendered_landing,
        # Only under `landing.visibility: signed_in`; a public page writes the
        # same artifacts it always did.
        **landing_context,
        # Additive, and only when the caller holds the secrets: a render with
        # none in hand (the scaffold path) returns exactly the three artifacts
        # it always did, byte for byte.
        **secret_templates,
        # Under the predicate that renders the history location's `include`,
        # and nothing else: the snippet holds a variable reference, not a value,
        # so a render needs no secret in hand to write it.
        **(
            {_history_gate_template_path(): _history_gate_template_content()}
            if nginx_ctx["history_location"]
            else {}
        ),
        **identity_module,
    }


#: The design-system custom properties the landing page's inline stylesheet
#: uses. Read by name out of the resolved theme rather than copied as a whole
#: emitted block: the landing page is a standalone file with no stylesheet to
#: fall back on, so it wants only what it uses — and a rename must fail the
#: render loudly (see ``theme_css_variables``) instead of leaving a deployed
#: page quietly off-palette.
_LANDING_THEME_VARIABLES = (
    "--bg-primary",
    "--bg-panel",
    "--bg-elevated",
    "--text-primary",
    "--text-secondary",
    "--text-muted",
    "--color-accent",
    "--border-default",
    "--border-accent",
    # The downward card shadow, not --shadow-panel: that one is a drawer edge
    # shadow (`-4px 0 ...`), which reads as a left-hand glow on a card.
    "--shadow-dropdown",
)

#: What a baked custom-property value is allowed to look like. Values come from
#: the framework's own token tree rather than from operator config, so this is a
#: belt-and-braces guard on a string that lands inside a ``<style>`` element,
#: where HTML escaping would not save us from a ``</style>`` sequence.
_SAFE_CSS_VALUE_RE = re.compile(r"^[#A-Za-z0-9 ,.()%/_-]+$")


def _landing_context_json(landing_ctx: dict[str, Any], resolved_users: list[dict[str, Any]]) -> str:
    """The landing page's render context as the sidecar reads it.

    The same values the static page is rendered from, with every card item
    naming its roster card under ``card`` so the sidecar can mark the ones a
    session does not open. An item is a card when its ``url`` is exactly a
    roster entry's terminal mount, which is how :func:`_user_card` and
    :func:`_app_card` spell it; operator link items match none and stay
    unmarked.

    Args:
        landing_ctx: The context ``landing.html.j2`` was rendered from.
        resolved_users: The roster, people and shared entries alike.

    Returns:
        The context as sorted, indented JSON, so a re-render that changed
        nothing writes the same bytes.
    """
    from osprey.interfaces.common_middleware import url_mount_prefix

    cards_by_url = {
        f"{url_mount_prefix(entry['name'])}/": entry["name"] for entry in resolved_users
    }
    groups = []
    for group in landing_ctx["groups"]:
        items = []
        for item in group["items"]:
            card = cards_by_url.get(item.get("url", "")) if not item.get("sign_in") else None
            items.append({**item, "card": card} if card else dict(item))
        groups.append({**group, "items": items})
    return json.dumps({**landing_ctx, "groups": groups}, indent=2, sort_keys=True) + "\n"


def _landing_theme_blocks(root: dict[str, Any]) -> list[dict[str, Any]]:
    """Build the landing page's inline theme blocks from the deployment's ``web.theme``.

    The landing page is served by nginx as a flat file with no application
    behind it — it cannot link ``tokens.css``, and it has no theme picker and no
    ``localStorage``. So its palette is resolved here, at render time, and baked
    into the page:

    - ``web.theme`` naming a **family** (``"desy"``) yields TWO blocks: that
      family's dark values under ``:root``, and its light values under a
      ``prefers-color-scheme: light`` media query. Light/dark then follows each
      viewer's OS, which is the same thing the terminals behind this page do
      when configured with a bare family.
    - ``web.theme`` naming a **concrete id** (``"desy-light"``) yields ONE
      block and no media query — the deployment pinned a mode, and the landing
      page honors that pin exactly as the terminals do.

    The landing page deliberately uses the deployment-level theme and never a
    per-user one: it is shown before anyone has identified themselves.

    Args:
        root: The parsed facility config.

    Returns:
        Block dicts for ``landing.html.j2``: ``{"media": str|None,
        "color_scheme": str, "variables": [(name, value), ...]}``.

    Raises:
        ValueError: If a resolved value fails :data:`_SAFE_CSS_VALUE_RE`.
        MissingThemeVariableError: If the resolved theme does not define one of
            :data:`_LANDING_THEME_VARIABLES`.
    """
    from osprey.interfaces.design_system.theme_config import (
        family_of,
        load_theme_registry,
        resolve_pinned_mode,
        resolve_theme_id,
        theme_css_variables,
    )

    configured = str(as_dict(root.get("web")).get("theme") or "main")
    entries, defaults = load_theme_registry()
    resolved_id = resolve_theme_id(configured, entries, defaults, config_key="web.theme")
    pinned_mode = resolve_pinned_mode(configured, entries)

    #: (media query or None, color-scheme, theme id) per block to emit.
    wanted: list[tuple[str | None, str, str]]
    if pinned_mode is not None:
        wanted = [(None, pinned_mode, resolved_id)]
    else:
        family = family_of(resolved_id, entries) or "main"
        family_modes = defaults[family]
        wanted = [
            (None, "dark", family_modes["dark"]),
            ("(prefers-color-scheme: light)", "light", family_modes["light"]),
        ]

    blocks: list[dict[str, Any]] = []
    for media, color_scheme, theme_id in wanted:
        variables = theme_css_variables(theme_id, _LANDING_THEME_VARIABLES)
        for name, value in variables.items():
            if not _SAFE_CSS_VALUE_RE.match(value):
                raise ValueError(
                    f"theme {theme_id!r} value for {name!r} is not safe to inline "
                    f"into the landing page's <style>: {value!r}"
                )
        blocks.append(
            {
                "media": media,
                "color_scheme": color_scheme,
                "variables": list(variables.items()),
            }
        )
    return blocks


#: ``modules.web_terminals.external_origin``, as a whole-string match: a scheme,
#: a host, an optional port, and nothing else. No path (not even ``/``), no
#: query, no fragment, no credentials, no trailing slash — this value is compared
#: character-for-character against the ``Origin`` header a browser sends, and a
#: browser never puts any of those in one. Only ``http`` and ``https`` are
#: accepted: those are the two schemes this perimeter can serve, and a typo like
#: ``htps://`` would otherwise render an origin nothing can ever match. The host
#: is also written into nginx's ``server_name``, where a leading ``~`` would make
#: it a pattern, so its alphabet is a DNS name's or an IPv4 address's and nothing
#: else.
_EXTERNAL_ORIGIN_RE = re.compile(
    r"(?P<scheme>https?)://"
    r"(?P<host>[A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?)"
    r"(?::(?P<port>\d+))?"
)


def history_carriers(config: Any) -> list[str]:
    """The sidecar's history-page carriers, one ``KEY=value`` line each.

    Rendered only when :func:`~osprey.agent_record.config.history_page_deployed`
    holds; empty otherwise, so a deployment without the page renders no
    history carrier. The variable names come from
    :mod:`~osprey.services.auth_sidecar.roster_env`, which the sidecar reads
    them back through:

    * the history page's origin, where a login may return to ``/history/``;
    * ``own`` or ``all`` per roster entry (default ``own``);
    * a marker per role whose ``history`` is ``all``;
    * every named reader of the agent record (``agent_record.readers``) and
      the IdP identity of each reader that signs in without a roster entry.

    Args:
        config: The parsed facility config.

    Returns:
        The lines, in a fixed order, for the template to quote and emit.
    """
    if not history_page_deployed(config):
        return []
    root = as_dict(config)
    web_terminals = as_dict(as_dict(root.get("modules")).get("web_terminals"))
    lines = [f"{HISTORY_ORIGIN_VAR}={history_origin(config).origin}"]

    for user in authored_people(web_terminals):
        name = user if isinstance(user, str) else as_dict(user).get("name")
        if not isinstance(name, str) or not name:
            continue
        stated = as_dict(user).get("history") if isinstance(user, dict) else None
        value = HISTORY_ALL if stated == HISTORY_ALL else "own"
        lines.append(f"{ROSTER_HISTORY_VAR_PREFIX}{env_var_suffix(name)}={value}")

    roles = as_dict(as_dict(web_terminals.get("authorization")).get("roles"))
    lines.extend(
        f"{ROLE_HISTORY_VAR_PREFIX}{env_var_suffix(role)}={HISTORY_ALL}"
        for role in sorted(roles)
        if isinstance(role, str) and as_dict(roles[role]).get("history") == HISTORY_ALL
    )

    readers = reader_entries(config)
    lines.append(f"{READERS_VAR}={','.join(entry['name'] for entry in readers)}")
    for entry in readers:
        subject = entry.get("oidc_subject")
        if isinstance(subject, str) and subject.strip():
            suffix = env_var_suffix(entry["name"])
            lines.append(f"{READER_SUBJECT_VAR_PREFIX}{suffix}={subject.strip()}")
    return lines


def origin_host(origin: str) -> str:
    """The host of ``origin``, without scheme or port.

    Raises:
        ValueError: If ``origin`` is not ``scheme://host[:port]``.
    """
    match = _EXTERNAL_ORIGIN_RE.fullmatch(origin)
    if match is None:
        raise ValueError(f"{origin!r} is not an origin")
    return match.group("host")


def _configured_external_origin(root: dict[str, Any]) -> DeploymentOrigin | None:
    """``modules.web_terminals.external_origin`` as configured, validated.

    Returns ``None`` when the key is absent or blank — the derived origin then
    applies (:func:`_external_origin`). Otherwise the value is returned as a
    :class:`DeploymentOrigin` read off the match that validated it, its origin
    string verbatim after ``strip()``.

    Raises:
        ValueError: If the value is not a string, is not
            ``scheme://host[:port]`` and nothing else, or is an ``http`` origin
            while ``tls.enabled`` is true. Refused HERE rather than
            trusted, because nothing downstream would report it: the value is
            baked into every container as ``OSPREY_TERMINAL_EXTERNAL_ORIGIN``
            and compared against the browser's ``Origin`` as a whole string, so
            a trailing slash or a stray path segment produces a deployment whose
            pages all load and whose every write answers 403.
    """
    web_terminals = as_dict(as_dict(root.get("modules")).get("web_terminals"))
    if "external_origin" not in web_terminals:
        return None
    value = web_terminals.get("external_origin")
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError(
            f"modules.web_terminals.external_origin {value!r} is not a string; it must "
            "be the origin a browser reaches this deployment on, e.g. "
            "'https://terminals.example.org'"
        )
    origin = value.strip()
    if not origin:
        return None
    match = _EXTERNAL_ORIGIN_RE.fullmatch(origin)
    if not match:
        raise ValueError(
            f"modules.web_terminals.external_origin {origin!r} is not an origin. Set it "
            "to scheme://host[:port], where host is a DNS name or IPv4 address and "
            "nothing follows the host or port (e.g. 'https://terminals.example.org', "
            f"'http://terminals.example.org:8443'). See {PERIMETER_LIMITS_URL}"
        )
    if match.group("scheme") == "http" and _tls_enabled(web_terminals):
        raise ValueError(
            f"modules.web_terminals.external_origin {origin!r} is http while "
            "modules.web_terminals.tls.enabled is true. Set it to an https origin: nginx's "
            "plain port redirects every browser to this origin, so a cleartext one either "
            "returns them to the redirect itself or leaves TLS unused"
        )
    return _origin_from_match(match)


@dataclass(frozen=True)
class DeploymentOrigin:
    """The origin browsers reach this deployment on, with its scheme and host read off.

    Every question about who can reach the deployment is asked of this origin,
    never of ``deploy.fqdn`` alone: a configured ``external_origin`` names the
    address browsers actually use, and the fqdn is only its fallback. The parts
    come from the same derivation that builds :attr:`origin`, so no caller parses
    the URL again.

    Loopback-ness is judged by spelling only, with no DNS lookup: an IP literal
    counts when it is a loopback address and a name counts only when it is
    ``localhost``. A name that resolves to loopback today is still a name
    someone else controls.

    Attributes:
        origin: The origin string every absolute URL this deployment emits is
            built from (:func:`_external_origin`).
        scheme: ``"http"`` or ``"https"``.
        host: The origin's host as :func:`origin_host` reads it, lower-cased.
    """

    origin: str
    scheme: str
    host: str

    @property
    def is_loopback(self) -> bool:
        """Whether only this machine is named by the origin's host."""
        return is_loopback_bind(self.host)


def _origin_from_match(match: re.Match[str]) -> DeploymentOrigin:
    """The :class:`DeploymentOrigin` an :data:`_EXTERNAL_ORIGIN_RE` full match names."""
    return DeploymentOrigin(
        origin=match.group(0), scheme=match.group("scheme"), host=match.group("host").lower()
    )


def _external_origin(
    root: dict[str, Any],
    nginx_port: int,
    *,
    tls_enabled: bool,
    tls_port: int,
) -> str:
    """The origin string of :func:`_origin_parts`."""
    return _origin_parts(root, nginx_port, tls_enabled=tls_enabled, tls_port=tls_port).origin


def _origin_parts(
    root: dict[str, Any],
    nginx_port: int,
    *,
    tls_enabled: bool,
    tls_port: int,
) -> DeploymentOrigin:
    """Build the one origin every absolute URL this deployment emits is derived from.

    Four consumers depend on it. Three need an absolute URL that a browser will
    actually resolve: the landing link baked into each container
    (:func:`_landing_url`), the auth sidecar's OIDC ``redirect_uri``, and the
    ``OSPREY_TERMINAL_EXTERNAL_ORIGIN`` each per-user app checks a mutating
    request's ``Origin`` against. The fourth is nginx: it serves content only on
    this origin's host and redirects every other name to it. All four must agree
    exactly — an IdP rejects a ``redirect_uri`` that isn't character-for-character
    the registered one, a landing link on a different origin would drop the
    session cookie, an ``Origin`` that does not match is refused, and a page nginx
    served under another name would load and then have every write refused — so
    they come from here rather than being assembled four times.

    ``modules.web_terminals.external_origin`` WINS when set, and is returned
    verbatim. It exists because the derivation below describes only the topology
    where a browser talks to THIS nginx directly. A facility load balancer or
    ingress proxy terminating TLS in front of it (the shape
    ``auth.allow_insecure_http`` is documented for) is a supported deployment in
    which the browser's origin is the front terminator's — a different host, and
    usually a different scheme — and nothing derivable from this config can name
    it. Without the override every write from such a deployment is refused while
    the pages themselves load, which reads as a broken app rather than as a
    configuration gap.

    Otherwise the origin is derived. Scheme and port follow ``tls.enabled``:
    with TLS on, the TLS server is the sole content server (the plain listener
    only redirects to it), so the origin is ``https`` on ``tls.port``. The
    default 443 is left implicit — both the canonical origin serialization and
    the form an IdP client registration is normally written in — while any other
    ``tls.port`` is spelled out, because a browser reaching a non-default port
    sends it in the ``Origin`` header and an IdP would reject a
    ``redirect_uri`` that omitted it. With TLS off the origin is plain HTTP on
    the published ``nginx_port``. A default port left explicit here is not a
    mismatch: both ends of the ``Origin`` check normalize it away
    (:func:`osprey.interfaces.common_middleware._normalize_origin`).

    The derived host comes from ``deploy.fqdn``: the schema documents that field
    as reachable from developers' laptops (used in client-mode profiles),
    whereas ``deploy.host`` is only guaranteed SSH-resolvable (may be a bare
    `~/.ssh/config` alias, not a browser-reachable hostname).

    Args:
        root: The parsed facility config (``modules.web_terminals.external_origin``
            and ``deploy.fqdn`` are read).
        nginx_port: The published plain-HTTP port, used only when TLS is off and
            no origin is configured.
        tls_enabled: The parsed ``tls.enabled`` (see :func:`_auth_tls_context`).
        tls_port: The parsed ``tls.port`` (see :func:`_auth_tls_context`), used
            only when TLS is on and no origin is configured. Left out of the
            origin when it is :data:`_HTTPS_DEFAULT_PORT`. Required rather than
            defaulted: a caller that forgot it would silently derive the 443
            origin for a deployment listening somewhere else, and the symptom —
            every write refused while every page loads — points at neither this
            function nor the caller.

    Raises:
        ValueError: If ``modules.web_terminals.external_origin`` is set to
            something that is not an origin (see
            :func:`_configured_external_origin`), or if it is unset and
            ``deploy.fqdn`` is missing or blank, or names something other than
            a host name or IPv4 address.
    """
    configured = _configured_external_origin(root)
    if configured is not None:
        return configured
    deploy = as_dict(root.get("deploy"))
    host = str(deploy.get("fqdn") or "").strip()
    if not host:
        raise ValueError(
            "deploy.fqdn is required to render modules.web_terminals landing_url "
            "(OSPREY_TERMINAL_LANDING_URL) when at least one user is configured "
            "or authentication is enabled. Set it, or — when a load balancer in "
            "front of this nginx is what browsers actually reach — set "
            "modules.web_terminals.external_origin to that address"
        )
    if not tls_enabled:
        origin = f"http://{host}:{nginx_port}"
    elif tls_port == _HTTPS_DEFAULT_PORT:
        origin = f"https://{host}"
    else:
        origin = f"https://{host}:{tls_port}"
    match = _EXTERNAL_ORIGIN_RE.fullmatch(origin)
    if match is None:
        raise ValueError(
            f"deploy.fqdn {host!r} is not a host. Set it to a DNS host name or IPv4 "
            "address, or set modules.web_terminals.external_origin to the address "
            f"browsers open. See {PERIMETER_LIMITS_URL}"
        )
    return _origin_from_match(match)


def deployment_origin(config: Any) -> DeploymentOrigin:
    """The origin a browser reaches this deployment's web terminals on, in parts.

    Args:
        config: The rendered deployment config (``build/config.yml`` as loaded).

    Returns:
        The :class:`DeploymentOrigin` whose ``origin`` is
        ``modules.web_terminals.external_origin`` verbatim when it is set;
        otherwise ``https://<fqdn>`` with TLS on (``https://<fqdn>:<tls_port>``
        when ``tls.port`` is not the default 443) and
        ``http://<fqdn>:<nginx_port>`` without.

    Raises:
        ValueError: If ``modules.web_terminals.nginx_port`` is set to something
            that is not an int; if ``modules.web_terminals.external_origin`` is set to
            something that is not an origin; or if it is unset and
            ``deploy.fqdn`` is missing or blank — the values an origin cannot be
            assembled without.
    """
    root = as_dict(config)
    web_terminals = as_dict(as_dict(root.get("modules")).get("web_terminals"))
    nginx_port = resolve_nginx_port(root)
    auth_tls_ctx = _auth_tls_context(web_terminals)
    return _origin_parts(
        root,
        nginx_port,
        tls_enabled=bool(auth_tls_ctx["tls_enabled"]),
        tls_port=int(auth_tls_ctx["tls_port"]),
    )


#: The refusal of a set ``external_origin`` beside an unset ``history_origin``;
#: the lint reports the same words.
HISTORY_ORIGIN_REQUIRED = (
    "modules.web_terminals.external_origin is set and "
    "modules.web_terminals.history_origin is not. With an external origin the "
    "address browsers reach the history page on cannot be derived either; "
    "set history_origin to it (scheme://host[:port])"
)


def invalid_history_origin(stated: Any) -> str:
    """The refusal of a ``history_origin`` that is not an origin; the lint reports the same words."""
    return (
        "modules.web_terminals.history_origin must be scheme://host[:port] and "
        f"nothing else (no path, no trailing slash), got {stated!r}"
    )


def history_origin(config: Any) -> DeploymentOrigin:
    """The origin a browser reaches the history page on, in parts.

    The history page's origin is a second server of the web tier's nginx, on
    its own port. Every absolute URL that names it — the printed link, the
    documented one and the redirect a bare bookmark is healed with — is built
    from this one derivation, so none of them can land somewhere the others do
    not.

    Args:
        config: The rendered deployment config (``build/config.yml`` as loaded).

    Returns:
        The :class:`DeploymentOrigin` whose ``origin`` is
        ``modules.web_terminals.history_origin`` verbatim when it is set;
        otherwise ``<scheme>://<deploy.fqdn>:<history port>``, ``https`` with
        ``tls.enabled`` and ``http`` without. The port is always spelled out:
        the history page's origin never sits on a scheme's default port.

    Raises:
        ValueError: If ``modules.web_terminals.history_origin`` is set to
            something that is not an origin; if it is unset while
            ``modules.web_terminals.external_origin`` is set, because whatever
            stands in front of this nginx is then what browsers reach and
            nothing here can name its address for the history page either; if
            it is unset and ``deploy.fqdn`` is missing or is not a host; or if
            ``modules.web_terminals.history_port`` is not a port.
    """
    root = as_dict(config)
    web_terminals = as_dict(as_dict(root.get("modules")).get("web_terminals"))
    stated = web_terminals.get("history_origin")
    if stated is not None:
        match = _EXTERNAL_ORIGIN_RE.fullmatch(stated.strip()) if isinstance(stated, str) else None
        if match is None:
            raise ValueError(invalid_history_origin(stated))
        return _origin_from_match(match)
    if _configured_external_origin(root) is not None:
        raise ValueError(HISTORY_ORIGIN_REQUIRED)
    host = str(as_dict(root.get("deploy")).get("fqdn") or "").strip()
    if not host:
        raise ValueError(
            "deploy.fqdn is required to name the history page's origin. Set it, or "
            "set modules.web_terminals.history_origin to the address browsers reach "
            "the history page on"
        )
    scheme = "https" if _tls_enabled(web_terminals) else "http"
    match = _EXTERNAL_ORIGIN_RE.fullmatch(f"{scheme}://{host}:{history_origin_port(root)}")
    if match is None:
        raise ValueError(
            f"deploy.fqdn {host!r} is not a host. Set it to a DNS host name or IPv4 "
            "address, or set modules.web_terminals.history_origin to the address "
            "browsers reach the history page on"
        )
    return _origin_from_match(match)


def serves_history_origin(config: Any) -> bool:
    """Whether this deployment's nginx carries the history page's server.

    It does exactly when the history page is served
    (:func:`~osprey.agent_record.config.history_page_deployed`): the page is
    all that origin answers. A named reader on the deploy host reads the agent
    record's read API with their own credential, which needs no server of its
    own.
    """
    return history_page_deployed(as_dict(config))


def _history_origin_context(root: dict[str, Any]) -> dict[str, Any]:
    """What ``nginx.conf.j2`` renders the history page's server from.

    Config only: no file, no clock and no running service is asked, so every
    render of one config writes the same server.

    Returns:
        ``history_origin_server`` false and nothing else when the deployment
        serves no history page; otherwise the port the server listens on.

    Raises:
        ValueError: As :func:`history_origin`.
    """
    if not serves_history_origin(root):
        return {"history_origin_server": False}
    # Resolved here so a config whose origin cannot be named is refused by the
    # render, in that function's words, before nginx is written.
    history_origin(root)
    return {"history_origin_server": True, "history_origin_port": history_origin_port(root)}


def _history_location_context(root: dict[str, Any], terminal_origin: str) -> dict[str, Any]:
    """What ``nginx.conf.j2`` renders the history page's locations from.

    Args:
        root: The rendered deployment config.
        terminal_origin: The origin the terminals and their sign-in are served
            on — ``external_origin`` when it is set, the derived one otherwise.
            Never empty when the page is deployed, because the page implies the
            sidecar and the sidecar implies an origin.

    Returns:
        ``history_location`` false and nothing else when the page is not
        deployed. Otherwise the loopback port the history app is published on,
        the name the gate snippet is included under, and the sign-in URL a
        signed-out navigation is sent to, up to the ``next`` value's path: the
        terminal origin's entry page, with the history page's origin
        percent-encoded as the start of ``next``. Absolute, because that origin has no
        sign-in of its own; the template appends the allowlisted path.
    """
    if not history_page_deployed(root):
        return {"history_location": False}
    # Imported function-locally: the route modules load the sidecar's web
    # framework, which a render has no other use for.
    from osprey.services.auth_sidecar.routes.entry import ENTRY_PATH
    from osprey.services.auth_sidecar.routes.login import FIELD_NEXT

    origin = history_origin(root).origin
    return {
        "history_location": True,
        "history_app_port": history_app_port(root),
        "history_gate_snippet": _HISTORY_GATE_SNIPPET,
        "history_sign_in": (f"{terminal_origin}{ENTRY_PATH}?{FIELD_NEXT}={quote(origin, safe='')}"),
    }


def deployment_external_origin(config: Any) -> str:
    """The origin a browser reaches this deployment's web terminals on.

    :func:`_external_origin` as a question a caller holding nothing but the
    rendered config can ask. Everything an operator is handed to open — the
    landing link, the auth sidecar's OIDC ``redirect_uri``, and the per-user
    login URL :func:`terminal_login_url` builds — comes from this one
    derivation, so a link printed by one verb cannot land on a different origin
    than the one the containers check a mutating request's ``Origin`` against.

    Args:
        config: The rendered deployment config (``build/config.yml`` as loaded).

    Returns:
        The ``origin`` of :func:`deployment_origin`.

    Raises:
        ValueError: As :func:`deployment_origin`.
    """
    return deployment_origin(config).origin


def terminal_login_url(config: Any, username: str, secret: str) -> str:
    """One user's ``?token=`` login URL — the way in when nginx authenticates nobody.

    With ``auth.method: none`` (the default) nginx injects no operator secret and
    runs no login flow, so the per-user app's own gate is the only one standing:
    a browser arrives with no cookie, and the single way to get one is a GET to
    that user's terminal carrying the operator secret as ``?token=``. The app
    exchanges it for the session cookie and redirects to the token-stripped URL.
    Nothing else in a multi-user deployment hands that URL out, which is why this
    exists as a verb (``osprey users login-url``) rather than as a line printed
    once during a deploy that may have scrolled away.

    The secret is percent-encoded into the query. It is generated by
    ``token_urlsafe`` and so needs no escaping today; encoding it anyway means an
    operator who pinned a secret of their own by hand in the deploy ``.env`` gets
    a URL that still means what it says.

    Args:
        config: The rendered deployment config, for the origin
            (:func:`deployment_external_origin`).
        username: The roster user this URL is for. Rendered into the path as the
            nginx location key, exactly as the perimeter spells it.
        secret: That user's operator secret, read from the deploy ``.env``. Never
            logged by anything here — the caller owns where the URL goes.

    Returns:
        ``<origin>/u/<user>/?token=<secret>``.

    Raises:
        ValueError: Whatever :func:`deployment_external_origin` raises.
    """
    from osprey.interfaces.common_middleware import url_mount_prefix

    origin = deployment_external_origin(config)
    return f"{origin}{url_mount_prefix(username)}/?token={quote(secret, safe='')}"


def _landing_url(
    root: dict[str, Any],
    nginx_port: int,
    *,
    tls_enabled: bool = False,
    tls_port: int,
) -> str:
    """The absolute origin baked into every service's ``OSPREY_TERMINAL_LANDING_URL``.

    Per-user containers only get this value once, at container start (env vars, not
    request time), so resolving it can't be deferred to the browser. It is the
    deployment's external origin verbatim (:func:`_external_origin`), the one value
    the perimeter serves on, which is what keeps a "back to landing" link and an
    OIDC ``redirect_uri`` on the same origin by construction.
    """
    return _external_origin(root, nginx_port, tls_enabled=tls_enabled, tls_port=tls_port)


def _user_card(resolved_user: dict[str, Any], token_login_names: frozenset[str]) -> dict[str, Any]:
    """Build one ``users``-group landing card from a resolved person entry.

    Every card carries ``token_login``, the auth posture this user's terminal is
    entered under: ``True`` when the way in is that user's ``?token=`` URL,
    ``False`` when a login page stands in front of it. Unlike ``sublabel`` it is
    always present rather than added-when-set, because it answers a question
    every card has an answer to — an absent key would read as "no posture"
    rather than "signs in".

    A ``sublabel`` key carries the tier name; the badge is present unless the
    tier and roster names are the same word. The badge exists to say which tier
    a login belongs to, so a card whose label already says it would only repeat
    itself. Compared case-insensitively because the badge is rendered
    uppercase, so ``Ops``/``ops`` would look duplicated too.

    Args:
        resolved_user: One :func:`osprey.deployment.web_terminals.roster.resolve_cards`
            entry (``name``, ``tier`` and ``render`` are read).
        token_login_names: The roster names
            :func:`osprey.deployment.deploy_summary.token_login_users` returned for
            this deployment, membership in which is this card's ``token_login``.

    Returns:
        ``{"label", "login_name", "url", "token_login"}``, plus ``"sublabel"``
        (the tier name) when ``tier`` is a non-empty string that differs from
        the user's own name. ``login_name`` is the roster name the landing
        page's ``osprey users login-url`` hint names.
    """
    from osprey.interfaces.common_middleware import url_mount_prefix

    name = resolved_user["name"]
    card: dict[str, Any] = {
        "label": name,
        "login_name": name,
        "url": f"{url_mount_prefix(name)}/",
        "token_login": name in token_login_names,
    }
    # The badge names the card's tier, never its render: a card on a derived
    # group runs a render named by its applications, which no operator reads
    # as a tier. A hand-built entry without a tier falls back to its render.
    tier = resolved_user.get("tier") or resolved_user.get("render")
    if isinstance(tier, str) and tier and tier.casefold() != name.casefold():
        card["sublabel"] = tier
    return card


def _app_card(app_entry: dict[str, Any], token_login_names: frozenset[str]) -> dict[str, Any]:
    """Build one ``apps``-group landing card from a resolved shared app entry.

    The card is titled by the app's ``name:`` — the entry's ``display_name``,
    which is also the card's browser-tab title and its sidecar chooser label —
    and falls back to the app name when the app carries no title. It links to
    the app's ``/u/<name>/`` mount like a person's card and carries the same
    ``token_login`` posture, but no ``sublabel``: an app is not a tier, and no
    ``login_name``: ``osprey users login-url`` addresses people, so the landing
    page prints no login-url hint under an app card.

    Args:
        app_entry: A resolved roster entry for which
            :func:`~osprey.deployment.web_terminals.roster.is_app_entry` holds.
        token_login_names: As for :func:`_user_card`.

    Returns:
        ``{"label", "url", "token_login"}``.
    """
    from osprey.interfaces.common_middleware import url_mount_prefix

    name = app_entry["name"]
    title = app_entry.get("display_name")
    return {
        "label": title if isinstance(title, str) and title else name,
        "url": f"{url_mount_prefix(name)}/",
        "token_login": name in token_login_names,
    }


_SHARED_LABEL = "Shared logins"
"""Default heading of a ``{type: shared}`` landing group."""

_DEFAULT_LANDING_GROUPS: tuple[dict[str, str], ...] = ({"type": "users"}, {"type": "shared"})
"""The ``landing.groups`` a deployment that sets none renders: people, then shared logins."""


def _build_groups(
    landing_cfg: dict[str, Any],
    resolved_users: list[dict[str, Any]],
    token_login_names: frozenset[str],
    *,
    sign_in_url: str,
) -> list[dict[str, Any]]:
    """Transform config ``landing.groups`` into the template's ``groups`` shape:
    plain dicts with a ``label`` and an ``items`` key, since landing.html.j2
    uses bracket subscript (``group["items"]``) throughout.

    Groups render in the order the operator lists them. Three types exist:

    * ``{type: users}`` — one card per person on the roster (see
      :func:`_user_groups`), headed ``label`` or ``"Terminals"``.
    * ``{type: shared}`` — one card per ``shared:`` login, in ``shared:``
      order, titled by the login file's ``name:`` (see :func:`_app_card`),
      headed ``label`` or ``"Shared logins"`` and marked ``variant: "tray"``,
      the cue landing.html.j2 renders as an accent-edged panel so the page
      reads as people, then services.
    * ``{type: links, label, links}`` — ``links`` passed straight through as
      ``items`` (link cards carry neither a ``sublabel`` nor a posture).

    An omitted or empty ``landing.groups`` renders ``[{type: users}, {type:
    shared}]``. Every group is emitted even when it has no cards; the template's
    empty-items rule is the one place that decides whether a heading appears,
    so a deployment without ``shared:`` shows no shared-logins heading. Unrecognized or
    malformed group entries are dropped rather than raising: lint is the
    authoritative gate on schema well-formedness, this is just the render-time
    adapter.

    Args:
        landing_cfg: The already-dict-coerced ``modules.web_terminals.landing``
            section (only ``groups`` is read).
        resolved_users: :func:`osprey.deployment.web_terminals.roster.resolve_cards`
            output, in roster order: the people, then the shared app entries.
        token_login_names: The roster names
            :func:`osprey.deployment.deploy_summary.token_login_users` returned for
            this deployment, threaded down onto each person and app card as
            ``token_login``. ``links`` groups get no posture — a link is not a
            terminal.
        sign_in_url: The site-relative path of the card-less sign-in route, the
            href of the one item a ``names: hidden`` users section carries.

    Returns:
        ``[{label, items, variant?}, ...]`` in operator order.
    """
    groups_raw = landing_cfg.get("groups")
    if not isinstance(groups_raw, list) or not groups_raw:
        groups_raw = list(_DEFAULT_LANDING_GROUPS)

    people = [entry for entry in resolved_users if not is_app_entry(entry)]
    apps = [entry for entry in resolved_users if is_app_entry(entry)]
    groups: list[dict[str, Any]] = []
    for entry in groups_raw:
        entry = as_dict(entry)
        group_type = entry.get("type")
        label = entry.get("label")
        if group_type == "users":
            groups.append(
                _user_groups(
                    people,
                    label,
                    token_login_names,
                    names_hidden=entry.get("names") == "hidden",
                    sign_in_url=sign_in_url,
                )
            )
        elif group_type == "shared":
            groups.append(
                {
                    "label": label if isinstance(label, str) and label else _SHARED_LABEL,
                    "items": [_app_card(app, token_login_names) for app in apps],
                    "variant": "tray",
                }
            )
        elif group_type == "links":
            links = entry.get("links")
            items = [as_dict(link) for link in links] if isinstance(links, list) else []
            groups.append({"label": label or "", "items": items})
    return groups


def _user_groups(
    people: list[dict[str, Any]],
    default_label: Any,
    token_login_names: frozenset[str],
    *,
    names_hidden: bool,
    sign_in_url: str,
) -> dict[str, Any]:
    """Build the one section a ``{type: "users"}`` entry renders.

    The section is emitted always — even empty, so landing.html.j2's own
    empty-items suppression stays the single rule that decides whether a
    heading appears.

    Args:
        people: The person entries of :func:`resolve_cards` output, in
            roster order; shared login entries are the ``shared`` group's.
        default_label: The ``{type: "users"}`` entry's own ``label``. Anything
            that is not a non-empty string falls back to ``"Terminals"``.
        token_login_names: Passed straight to :func:`_user_card`, which turns
            membership into that card's ``token_login``.
        names_hidden: When true and the section has at least one card, its
            cards are replaced by the single item
            ``{label, url: sign_in_url, sign_in: True}``. An empty section stays
            empty, so no button appears that hides nobody.
        sign_in_url: The href of that sign-in item.

    Returns:
        ``{label, items}``; under ``names_hidden`` ``items`` is the one sign-in
        item.
    """
    label = default_label if isinstance(default_label, str) and default_label else "Terminals"
    items = [_user_card(person, token_login_names) for person in people]
    if names_hidden and items:
        items = [{"label": _SIGN_IN_LABEL, "url": sign_in_url, "sign_in": True}]
    return {"label": label, "items": items}


def _tls_enabled(web_terminals: dict[str, Any]) -> bool:
    """``modules.web_terminals.tls.enabled``, parsed."""
    return bool(as_dict(web_terminals.get("tls")).get("enabled", False))


def resolve_auth_image(
    web_terminals: dict[str, Any], registry_cfg: Any, project_name: str
) -> str | None:
    """The image the auth sidecar's compose service runs, or ``None`` for the local tag.

    An explicit ``auth.image`` wins in either image source: the deployment
    pinned an external sidecar. Otherwise registry mode names the sidecar like
    every other image the deployment pushes, under ``registry.url`` and the
    tag :func:`resolve_image_tag` resolves, as ``<project>-auth`` -- the local
    tag's name, so both sources call the sidecar the same thing. Local mode,
    and registry mode with no ``registry.url`` (which the render refuses),
    return ``None``, and the compose template falls back to
    ``<project>-auth:local``.
    """
    pinned = as_dict(web_terminals.get("auth")).get("image")
    if pinned:
        return str(pinned)
    if effective_image_source(web_terminals) == "local":
        return None
    registry_url = configured_registry_url(registry_cfg)
    if not registry_url:
        return None
    return f"{registry_url}/{project_name}-auth:{resolve_image_tag(web_terminals)}"


def _auth_tls_context(web_terminals: dict[str, Any], *, base: int | None = None) -> dict[str, Any]:
    """Read the ``web_terminals.auth``/``web_terminals.tls`` stanzas into the context
    keys the nginx seam and the auth sidecar's compose service consume.

    This is the single place ``modules.web_terminals.auth`` is parsed: the nginx
    template, the compose overlay and the lint rules all read the keys returned
    here rather than the raw config, so there is one definition of what an
    ``auth`` stanza means. **This function renders nothing** — it derives values;
    the templates turn ``tls_enabled``/``tls_port``/``auth_method`` into the
    actual `listen <tls_port> ssl` / `auth_request` directives.

    Both stanzas remain entirely optional. ``tls`` defaults to off; ``auth``
    defaults to ``token``, today's magic-link posture. Every value is read defensively (wrong-typed entries
    fall back to their default, as everywhere else in this module — lint is the
    authoritative gate on schema well-formedness) with one exception: an
    ``auth.method`` string naming a method that does not exist raises, because
    the resulting deployment would emit an auth seam nothing can answer.

    The four methods and what they mean:

    * ``none`` — OPEN, navigation-only. Everyone who can reach nginx is
      trusted; nginx vouches for every request to a terminal by
      injecting that user's terminal secret, so the landing page needs no
      login and no token. No sidecar.
    * ``token`` — the DEFAULT. No login wall and no sidecar; nginx injects
      nothing, so each terminal's own ``?token=`` -> cookie exchange is the one
      gate and a browser passes it once per user via the minted login URL.
    * ``password`` / ``oidc`` — a login wall: the auth sidecar answers every
      ``auth_request`` and nginx injects the secret only behind it.

    Every consumer decides on the derived booleans below rather than on the
    method name, so a new method cannot fork a branch somebody forgot:

    * ``sidecar_active`` — a sidecar service is rendered and every
      location carries an ``auth_request`` (``password``/``oidc``).
    * ``inject_secret`` — nginx injects the per-user terminal secret on
      every location (``password``/``oidc``/``none``; NOT ``token``).
    * ``walled`` — a login wall stands in front of the roster. Identical to
      ``sidecar_active``; spelled separately because its readers ask a
      different question (who has a login) than the sidecar's do.
    * ``token_exchange`` — the browser reaches every terminal through the
      per-user magic link (``token`` only).
    * ``open_perimeter`` — nginx vouches for every terminal with no
      wall in front of it (``none`` only). Derived here rather than recombined
      as ``inject_secret and not sidecar_active`` by each reader, because it is
      the posture the perimeter stamp, the egress deploy gate and the lint rule
      all key on and a second spelling of it is a second thing to get wrong.

    Args:
        web_terminals: The already-unwrapped ``modules.web_terminals`` dict (as
            passed to :func:`render_web_terminals`'s Jinja contexts).
        base: The port base this deployment resolved, from
            :func:`osprey.port_layout.resolve_port_base`. Only consulted when
            ``auth.port`` is unset, in which case the sidecar takes the ``auth``
            slot of *this* deployment's block. ``None`` means the layout's own
            default base, which is right only for the callers that read the
            derived booleans and never look at ``auth_port`` at all.

    Returns:
        A dict with the auth keys ``auth_method`` (one of
        :data:`SUPPORTED_AUTH_METHODS`, defaults to ``"token"``), the derived
        booleans
        ``sidecar_active``/``inject_secret``/``walled``/``token_exchange``/``open_perimeter``
        described above, ``auth_port``
        (int, the sidecar's listen port), ``auth_session_lifetime`` (int
        seconds), ``auth_allow_insecure_http`` (bool), ``auth_image`` (the explicit ``auth.image``
        or ``None``; :func:`resolve_auth_image` adds the registry default),
        ``auth_oidc_issuer`` (str or ``None``),
        ``auth_oidc_client_id_env``/``auth_oidc_client_secret_env`` (the env-var
        *names* the sidecar reads its OIDC client credentials from — never the
        credentials themselves), ``auth_oidc_claim`` (str or ``None``, the
        ID-token claim carrying the identity to map onto a roster user),
        ``auth_oidc_scopes`` (str or ``None``, the space-joined scope list the
        login route requests) and ``auth_oidc_claims_in_id_token`` (bool,
        whether the login route sends the OIDC ``claims`` request parameter
        asking for those claims in the ID token); plus
        the TLS keys ``tls_enabled`` (bool), ``tls_port`` (int, the listener
        both nginx ``listen`` lines and the derived external origin follow,
        defaulting to :data:`TLS_LISTEN_PORT`), ``https_default_port``
        (:data:`_HTTPS_DEFAULT_PORT`, so the template's port-in-redirect test
        and :func:`_external_origin` compare against one value) and
        ``tls_cert``/``tls_key`` (str path or ``None``, read only when
        ``tls_enabled``).

    Raises:
        ValueError: If ``auth.method`` is a non-empty string outside
            :data:`SUPPORTED_AUTH_METHODS`.
    """
    auth = as_dict(web_terminals.get("auth"))
    tls = as_dict(web_terminals.get("tls"))
    oidc = as_dict(auth.get("oidc"))

    method = auth.get("method")
    auth_method = method if isinstance(method, str) and method else "token"
    if auth_method not in SUPPORTED_AUTH_METHODS:
        raise ValueError(
            f"modules.web_terminals.auth.method {auth_method!r} is not a supported "
            f"authentication method; expected one of {', '.join(SUPPORTED_AUTH_METHODS)}"
        )
    sidecar_active = auth_method in ("password", "oidc")

    return {
        "auth_method": auth_method,
        # The ONLY place the method name is interpreted; see the docstring.
        "sidecar_active": sidecar_active,
        "inject_secret": sidecar_active or auth_method == "none",
        "walled": sidecar_active,
        "token_exchange": auth_method == "token",
        "open_perimeter": auth_method == "none",
        "auth_port": _port_int(auth.get("port"), default_port(_AUTH_PORT_SLOT, base=base)),
        "auth_session_lifetime": _positive_int(
            auth.get("session_lifetime"), DEFAULT_SESSION_LIFETIME
        ),
        "auth_allow_insecure_http": bool(auth.get("allow_insecure_http", False)),
        "auth_image": auth.get("image") or None,
        "auth_oidc_issuer": oidc.get("issuer") or None,
        "auth_oidc_client_id_env": _non_empty_str(
            oidc.get("client_id_env"), _DEFAULT_OIDC_CLIENT_ID_ENV
        ),
        "auth_oidc_client_secret_env": _non_empty_str(
            oidc.get("client_secret_env"), _DEFAULT_OIDC_CLIENT_SECRET_ENV
        ),
        # Which ID-token claim carries the identity that maps onto a roster
        # user. Left as None when unset (rather than defaulted here) so the
        # compose service emits no OSPREY_AUTH_OIDC_CLAIM at all and the
        # sidecar's own documented default applies — one default, in one place.
        "auth_oidc_claim": _non_empty_str(oidc.get("claim"), "") or None,
        # The scopes to request at the authorization endpoint. Left as None
        # when unset — as with `claim`, an unauthored list emits no env line at
        # all and the sidecar's own documented default applies, so the default
        # lives in one place. `openid` is not enforced here: the sidecar
        # refuses a list without it, which keeps one rule in one place and
        # keeps a config edit from being the thing that removes it.
        "auth_oidc_scopes": _scope_list(oidc.get("scopes")),
        # Whether the login route sends the OIDC `claims` request parameter
        # asking for the claims the sidecar reads to be delivered in the ID
        # token. A provider that follows OIDC Core §5.4 strictly serves
        # scope-requested claims from UserInfo, which the sidecar never calls,
        # so against one of those `scopes` alone yields a token with no
        # identity claim. Off unless authored, and rendered only when on: the
        # sidecar derives the parameter's contents itself from the claims it
        # reads, so nothing here spells claims JSON.
        "auth_oidc_claims_in_id_token": bool(oidc.get("claims_in_id_token", False)),
        "tls_enabled": _tls_enabled(web_terminals),
        "tls_port": _port_int(tls.get("port"), TLS_LISTEN_PORT),
        # Carried alongside so the template's "is this the port a browser
        # assumes for https://" test reads the same constant `_external_origin`
        # does, rather than restating 443 as a literal. It is the scheme's port,
        # not this framework's default for an unset `tls.port` — the two are
        # equal today and mean different things.
        "https_default_port": _HTTPS_DEFAULT_PORT,
        "tls_cert": tls.get("cert"),
        "tls_key": tls.get("key"),
        # The HOST directory holding the certificate and key. Optional, and the
        # only key in this stanza that names a path on the deploy host rather
        # than one inside the nginx container: setting it makes the overlay
        # bind-mount that directory read-only at the container-side directory
        # `tls.cert` sits in, which is the step that otherwise has to be done by
        # hand. Left unset, nothing is mounted and the operator supplies the
        # mount themselves — the escape hatch for a facility whose certificates
        # arrive by some route a directory bind cannot express.
        "tls_host_cert_dir": _non_empty_str(tls.get("host_cert_dir"), "") or None,
        # Where that directory lands inside the container: the parent of
        # `tls.cert`. Derived rather than configured so the mount and the
        # `ssl_certificate` directive cannot name different places.
        "tls_mount_target": _tls_mount_target(tls),
    }


def _auth_throttle_problems(web_terminals: dict[str, Any]) -> list[str]:
    """Every reason ``modules.web_terminals.auth.throttle`` cannot build the login throttle.

    The one reader of the block, shared by the render refusal and the lint
    rule. A non-mapping ``auth`` is :func:`_auth_tls_context`'s and lint's
    ``invalid_auth_stanza`` concern, and an absent or empty ``throttle`` is the
    documented default and a key written with no value takes its own default;
    neither gives a problem. A key outside
    :data:`AUTH_THROTTLE_KEYS` is a problem, so a misspelt key is never ignored.
    Values are judged by the throttle's own
    :func:`~osprey.services.auth_sidecar.throttle.throttle_problems`, with the
    default standing in for an unauthored key.

    Returns:
        One message per problem, each naming the full dotted key.
    """
    auth = web_terminals.get("auth")
    if not isinstance(auth, dict):
        return []
    throttle = auth.get("throttle")
    if throttle is None:
        return []
    if not isinstance(throttle, dict):
        return [
            f"{_AUTH_THROTTLE_PATH} {throttle!r} is not a mapping of "
            f"{', '.join(AUTH_THROTTLE_KEYS)}"
        ]
    problems = [
        f"{_AUTH_THROTTLE_PATH}.{key} is not a throttle setting; expected one of "
        f"{', '.join(AUTH_THROTTLE_KEYS)}"
        for key in throttle
        if key not in AUTH_THROTTLE_KEYS
    ]
    authored = _authored_throttle(throttle)
    parameters: dict[str, Any] = dict(THROTTLE_DEFAULTS)
    parameters.update(authored)
    key_for = {parameter: key for key, parameter in AUTH_THROTTLE_KEYS.items()}
    for parameter, reason in throttle_problems(**parameters).items():
        key = key_for[parameter]
        suffix = "" if parameter in authored else " (default)"
        problems.append(f"{_AUTH_THROTTLE_PATH}.{key} {parameters[parameter]!r}{suffix} {reason}")
    return problems


def _authored_throttle(throttle: dict[str, Any]) -> dict[str, Any]:
    """The throttle parameters written with a value, keyed by ``AttemptThrottle`` keyword.

    A key written with no value is unset and takes the sidecar's default, exactly
    as a blank ``OSPREY_AUTH_THROTTLE_*`` variable does.
    """
    return {
        parameter: throttle[key]
        for key, parameter in AUTH_THROTTLE_KEYS.items()
        if throttle.get(key) is not None
    }


def _auth_throttle_context(web_terminals: dict[str, Any]) -> dict[str, int | float]:
    """The authored login-throttle parameters, keyed by ``AttemptThrottle`` keyword.

    Only the keys the deployment wrote a value for: an absent key and a key with
    no value both emit no env line, so the sidecar's own default applies and the
    default lives in one place.

    Raises:
        ValueError: If :func:`_auth_throttle_problems` names anything. The
            render refuses rather than falling back, because a field-wise
            fall-back could still produce a combination the throttle refuses,
            and ``--no-lint`` skips the lint rule that reports it first.
    """
    problems = _auth_throttle_problems(web_terminals)
    if problems:
        raise ValueError(
            "; ".join(problems)
            + ". Failed logins are slowed by these settings, so a value the login "
            "throttle cannot be built with is refused rather than replaced."
        )
    return _authored_throttle(as_dict(as_dict(web_terminals.get("auth")).get("throttle")))


def _authorization_context(web_terminals: dict[str, Any]) -> dict[str, Any]:
    """Read the ``web_terminals.authorization`` stanza into the context keys every
    role-aware consumer reads.

    This is the single place ``modules.web_terminals.authorization`` is parsed,
    exactly as :func:`_auth_tls_context` is for ``auth``/``tls``: render
    resolution, the auth sidecar's claim-to-role step and the lint rules all read
    the keys returned here rather than the raw stanza, so there is one definition
    of what an ``authorization`` block means. **This function resolves
    nothing** — it derives two static tables; which render a roster entry ends
    up with, and which role a login is granted, belong to their own consumers.

    The stanza has two halves, both optional::

        authorization:
          roles:
            operator: {tier: operator}
            expert:   {tier: physicist}
          claims:
            claim: groups
            map:
              dls-operators: operator
              dls-experts:   expert

    ``roles`` is the static half and applies in every auth posture: a roster
    entry's ``role:`` (carried through by
    :func:`~osprey.deployment.web_terminals.roster.normalize_users`) names one
    of these, and the role names the catalog render that entry runs as.
    ``claims`` is the OIDC half: it names the ID-token claim carrying group
    membership and maps that claim's VALUES onto the same role names.

    An absent stanza — which is every deployment written before roles existed —
    parses to the inert defaults (no roles, no claim, empty map). That is what
    keeps ``none``/``password``/``oidc``-without-claims deployments rendering
    exactly as they did.

    Wrong-typed containers are read defensively (a non-mapping
    ``authorization``, ``roles`` or ``claims`` becomes empty, as everywhere else
    in this module — lint is the authoritative gate on schema well-formedness),
    and a non-string role name is dropped rather than parsed, since no roster
    entry or claim value can name it. Three inputs raise instead, because each
    would bind a privilege SILENTLY WRONG rather than merely render an odd
    artifact:

    * **A role that names no render.** Every entry carrying that role would
      fall back to the deployment's default tier — a different privilege set
      than the operator wrote, with nothing said about the substitution.
    * **A claim map entry that cannot name a declared role** (an undeclared
      name, or a key/value of a type no login can ever match). The mapping is
      dead config: a login the operator believes carries that role does not.
    * **Half a ``claims`` stanza** — a claim with no map, or a map with no
      claim. Neither half resolves anything on its own.

    What deliberately does NOT raise here: role-name charset and ``$``-bearing
    values are lint's (``web_terminals.invalid_role_charset``,
    ``web_terminals.authorization_unsafe_value``), and a role naming a render
    that is not in the catalog is reported by lint's existing unknown-render
    rule once the role resolves to one.

    Args:
        web_terminals: The already-unwrapped ``modules.web_terminals`` dict (as
            passed to :func:`render_web_terminals`'s Jinja contexts).

    Returns:
        A dict with three keys, all present whether or not the stanza is:

        ``authorization_roles``
            ``{role name: render name}``, in declaration order; empty when no
            roles are declared. THE table the shared render helper reads.
        ``authorization_claim``
            The ID-token claim name carrying group membership, or ``None`` when
            the deployment maps no claim.
        ``authorization_claim_map``
            ``{claim value: role name}``, every value naming a key of
            ``authorization_roles``; empty when no claim is mapped. Resolution
            INTERSECTS a login's claim values with this table's keys and fails
            closed on an empty or ambiguous intersection — never
            first-match-wins — so this table's iteration order carries no
            meaning.

        The returned tables are always new objects: no consumer can edit the
        deployment's config through the table it was handed.

    Raises:
        ValueError: On any of the three incoherent inputs above. The message
            names every offender.
    """
    authorization = as_dict(web_terminals.get("authorization"))
    roles_raw = as_dict(authorization.get("roles"))
    claims_raw = as_dict(authorization.get("claims"))

    roles: dict[str, str] = {}
    renderless: list[str] = []
    for role_name, entry in roles_raw.items():
        if not isinstance(role_name, str):
            # Unreferenceable rather than wrong: a roster `role:` and a claim
            # value are both strings, so nothing can ever name this key. Lint
            # reports it; parsing it would only invent a role no one can use.
            continue
        tier = as_dict(entry).get("tier")
        if isinstance(tier, str) and tier.strip():
            roles[role_name] = tier
        else:
            renderless.append(role_name)
    if renderless:
        raise ValueError(
            "modules.web_terminals.authorization.roles "
            f"{', '.join(repr(name) for name in renderless)} name no render; each "
            "role is written as `<role>: {tier: <render>}`. Such a role is not "
            "inert — every roster entry carrying it would fall back to the "
            "deployment's default tier, which is a different privilege set than "
            "the one written here"
        )

    claim = _non_empty_str(claims_raw.get("claim"), "") or None
    claim_map: dict[str, str] = {}
    unmappable: list[str] = []
    for claim_value, role_name in as_dict(claims_raw.get("map")).items():
        if isinstance(claim_value, str) and isinstance(role_name, str) and role_name in roles:
            claim_map[claim_value] = role_name
        else:
            unmappable.append(f"{claim_value!r}: {role_name!r}")
    if unmappable:
        declared = ", ".join(repr(name) for name in roles) or "none"
        raise ValueError(
            f"modules.web_terminals.authorization.claims.map entries "
            f"{'; '.join(unmappable)} do not map a claim value onto a declared role "
            f"(declared roles: {declared}). Each entry reads `<claim value>: <role>`, "
            "and the role must be a key of authorization.roles — an entry naming "
            "anything else is dead config, so a login the operator believes carries "
            "that role does not"
        )

    if claims_raw and not (claim and claim_map):
        # Names what IS there and what is not, in that order: a message that
        # merely names the missing half reads as a description of the stanza
        # the operator wrote, which is the opposite of what they wrote.
        if not claim and not claim_map:
            present = "neither a claim nor a map"
        elif not claim:
            present = "a map but no claim"
        else:
            present = "a claim but no map"
        raise ValueError(
            "modules.web_terminals.authorization.claims needs both a 'claim' (the "
            "ID-token claim carrying group membership) and a non-empty 'map' of that "
            f"claim's values onto declared roles; this stanza has {present}. Neither "
            "half resolves a login on its own — drop the stanza, or complete it"
        )

    return {
        "authorization_roles": roles,
        "authorization_claim": claim,
        "authorization_claim_map": claim_map,
    }


def _check_tls_host_cert_dir(ctx: dict[str, Any]) -> None:
    """Refuse a ``tls.host_cert_dir`` that cannot deliver both files.

    One read-only bind mount covers the certificate *and* the key only when the
    two sit in the same directory inside the container, because the mount lands
    at the parent of ``tls.cert``. A key elsewhere would leave nginx reading a
    path nothing supplies — the exact silent failure this key exists to remove —
    so it is refused at render time rather than at nginx start.

    A relative ``host_cert_dir`` is refused for the same reason: compose
    resolves it against the project directory, so a deployment moved to another
    machine would mount a different (or missing) directory without saying so.

    Nothing is checked when the key is unset: that is the supported posture in
    which the operator supplies the mount themselves.
    """
    host_dir = ctx["tls_host_cert_dir"]
    if not host_dir:
        return
    if not ctx["tls_enabled"]:
        raise ValueError(
            "modules.web_terminals.tls.host_cert_dir is set but tls.enabled is false — "
            "the certificate directory would be mounted into an nginx that serves no "
            "HTTPS. Enable tls, or drop host_cert_dir"
        )
    if not posixpath.isabs(host_dir):
        raise ValueError(
            f"modules.web_terminals.tls.host_cert_dir {host_dir!r} must be an absolute "
            "path on the deploy host: compose resolves a relative bind source against "
            "the project directory, so the same config would mount a different "
            "directory elsewhere"
        )
    cert_dir = ctx["tls_mount_target"]
    key_dir = posixpath.dirname(_non_empty_str(ctx["tls_key"], "")) or None
    if cert_dir != key_dir:
        raise ValueError(
            "modules.web_terminals.tls.cert and tls.key must sit in the same directory "
            f"when host_cert_dir is set (cert is in {cert_dir!r}, key in {key_dir!r}): "
            "host_cert_dir is mounted at the certificate's directory, so a key outside "
            "it would not be present in the container"
        )


def _tls_mount_target(tls: dict[str, Any]) -> str | None:
    """The in-container directory ``tls.host_cert_dir`` is mounted at.

    The parent of ``tls.cert``, so a mounted directory always lands exactly
    where nginx's ``ssl_certificate`` looks. Returns ``None`` when there is
    nothing to mount or no certificate path to derive it from; the caller
    validates that ``tls.key`` shares the directory, which is what makes a
    single mount sufficient for both files.
    """
    cert = _non_empty_str(tls.get("cert"), "")
    if not cert:
        return None
    return posixpath.dirname(cert) or None


def _positive_int(value: Any, default: int) -> int:
    """A config value read as a positive int, falling back to ``default``.

    What counts as a positive integer — ``bool`` excluded, because it passes
    ``isinstance(..., int)`` and ``auth.port: true`` becoming port 1 would be a
    baffling deployment — is
    :func:`osprey.config_guards.is_positive_int`'s definition.

    This reader falls back rather than refusing, unlike the guard's refusing
    forms. Lint owns the diagnostic for an unusable value
    (``web_terminals.invalid_session_lifetime``,
    ``web_terminals.invalid_listener_port``), and :func:`_port_int` needs the
    whole invalid domain to land on one default.
    """
    return value if is_positive_int(value) else default


def _port_int(value: Any, default: int) -> int:
    """A config value read as a TCP port, falling back to ``default``.

    :func:`_positive_int` bounded above by the highest port there is, so the
    whole invalid domain — non-int, ``bool``, ``0``, negative, and anything past
    :data:`osprey.port_layout._MAX_PORT` — lands on the same default. That is
    what makes lint's finding for a bad ``tls.port``/``auth.port`` honest when it
    says the render falls back: a value of ``70000`` would otherwise reach a
    ``listen`` directive nginx refuses at startup.
    """
    port = _positive_int(value, 0)
    return port if 0 < port <= _MAX_PORT else default


def _non_empty_str(value: Any, default: str) -> str:
    """A config value read as a non-empty string, falling back to ``default``."""
    return value if isinstance(value, str) and value.strip() else default


def _blank_scope_index(value: Any) -> int | None:
    """The index of the first ``auth.oidc.scopes`` entry that is blank.

    A blank entry is an authoring slip with no legitimate reading, and it is
    the one unusable shape a reader can point at precisely. Only a list or
    tuple carries indices, so every other shape — a bare string included —
    returns ``None`` and is left to :func:`_scope_list` to judge.
    """
    if not isinstance(value, list | tuple):
        return None
    for index, item in enumerate(value):
        if isinstance(item, str) and not item.strip():
            return index
    return None


def _scope_list(value: Any) -> str | None:
    """``auth.oidc.scopes`` read as the space-separated string OAuth spells.

    A list of strings is the authored shape; a bare string is accepted as
    already-joined scopes, because that is what an operator who has copied the
    line out of their IdP's documentation will write. Anything else — an empty
    list, and a list with a blank entry — reads as unset, which renders no env
    line and leaves the sidecar's own default in force.
    """
    if isinstance(value, str):
        return " ".join(value.split()) or None
    if isinstance(value, list | tuple) and all(isinstance(item, str) for item in value):
        stripped = [item.strip() for item in value]
        if not stripped or any(not item for item in stripped):
            return None
        return " ".join(stripped)
    return None


#: The audit identities that belong to a SERVICE rather than to a person: the
#: auth sidecar's fixed one, one per dispatch worker (``dispatch-worker-1``,
#: ``dispatch-worker-2``, ...), and the fixed identity of every other recording
#: service (``compose_generator.FIXED_SERVICE_AUDIT_IDENTITIES`` — imported
#: rather than re-listed, so a service that gains an identity gains this
#: protection in the same edit). A roster user carrying one of these names is
#: not a cosmetic clash — the user's terminal would bind, read-write, the very
#: host directories that service writes its own records into, so the user could
#: read and write the spool and state of the component that records them.
#:
#: A module constant has no config in scope, so the set is every name the
#: generator CAN produce rather than the ones this deployment does:
#:
#: * a lane queueserver's identity for every lane key (``queueserver``,
#:   ``<lane>-queueserver``), and any other ``<name>-queueserver`` besides, so a
#:   roster name can never claim the directory of a lane that does not exist
#:   yet;
#: * the history page's;
#: * every bridge's (``teams-bridge``, ...), whose spool and state directories
#:   sit beside the users' own, and ``operator``, the agent record's host
#:   credential, which reads every identity's record.
_QUEUESERVER_AUDIT_IDENTITIES = tuple(
    "queueserver" if lane == LANE_ONE else f"{lane.replace('_', '-')}-queueserver"
    for lane in LANE_KEYS
)
_RESERVED_AUDIT_IDENTITY_RE = re.compile(
    "^(?:"
    + "|".join(
        [
            re.escape(AUTH_SIDECAR_AUDIT_IDENTITY),
            rf"{re.escape(DISPATCH_WORKER_SERVICE_PREFIX)}-\d+",
            *(re.escape(identity) for identity in sorted(FIXED_SERVICE_AUDIT_IDENTITIES.values())),
            *(re.escape(identity) for identity in _QUEUESERVER_AUDIT_IDENTITIES),
            r".+-queueserver",
            re.escape(HISTORY_SERVICE),
            *(
                re.escape(identity)
                for identity in sorted({OPERATOR_IDENTITY, *BRIDGE_IDENTITIES.values()})
            ),
        ]
    )
    + ")$"
)


def _check_roster_audit_identities(
    services: list[dict[str, Any]], app_identities: Mapping[str, str] | None = None
) -> None:
    """Fail-closed render gate: a roster name may not name a service's own directories.

    Unconditional on ``auth.method``, unlike :func:`_check_roster_charset`.
    Every roster name is a DIRECTORY name — the user's own ``var/spool/<user>/``
    and ``var/state/<user>/`` subdirectories, bound into that user's container
    read-write — and that is true whether or not the deployment authenticates.
    Two ways a name breaks it, both refused here:

    * **A service's own identity.** ``sidecar`` is the auth sidecar's own
      subdirectory, ``dispatch-worker-<n>`` is a worker's, and each entry of
      ``compose_generator.FIXED_SERVICE_AUDIT_IDENTITIES`` is some other
      recording service's. A user with that name gets a read-write bind onto
      the spool and state of the component that records them — the one place
      in the deployment where "your own subdirectory" must not be honoured
      literally.
    * **A name that is not one path segment.** The render emits
      ``./var/spool/<name>:<container>/var/spool/<name>`` verbatim, so
      ``../../etc`` is a bind whose host side resolves OUTSIDE the repo,
      read-write, into a container that runs agent-generated code — and
      ``alice`` beside ``Alice`` is two terminals sharing one subdirectory on a
      case-insensitive host filesystem, each able to write as the other.
      The charset is the same
      :data:`~osprey.deployment.web_terminals.roster.USERNAME_CHARSET_RE` the
      provisioning seam (``compose_generator.spool_identity_dir``) refuses an
      identity by, so the renderer and the provisioner agree about every name
      rather than one skipping what the other emits.

    Scope, stated because the neighbouring gate's is different: this one is
    about the name as a PATH, in every auth posture. :func:`_check_roster_charset`
    keeps owning the same charset as an *authorization identity* — the nginx
    location key and the auth subrequest's ``?user=`` value — which is a
    stricter-message concern that only applies with a login wall.

    A render-time refusal rather than a lint finding because lint is skippable
    (``--no-lint``) and the consequence is a mount, not a warning.

    A deployed application's ``audit_identity`` is a service's own identity
    in the same sense: its containers write facts as it, under
    ``var/spool/<identity>/``.

    Args:
        services: The resolved per-user service entries (each with a ``user``).
        app_identities: Every deployed application's audit identity, to the
            application holding it
            (:func:`~osprey.deployment.compose_generator.deployed_app_audit_identities`).

    Raises:
        ValueError: If any roster name is a service's own identity, or is
            not usable as a single path segment. The message names every
            offender.
    """
    app_identities = app_identities or {}
    taken = [
        f"{service['user']!r} (application {app_identities[service['user']]!r})"
        for service in services
        if service["user"] in app_identities
    ]
    if taken:
        raise ValueError(
            f"modules.web_terminals.users {', '.join(taken)} take a deployed "
            "application's audit identity. Each user's container binds "
            "var/spool/<user>/ and var/state/<user>/ read-write, so such a user could "
            "write facts as that application and read its state. Rename the roster entry."
        )
    reserved = [
        service["user"]
        for service in services
        if _RESERVED_AUDIT_IDENTITY_RE.fullmatch(service["user"])
    ]
    if reserved:
        raise ValueError(
            f"modules.web_terminals.users {', '.join(repr(name) for name in reserved)} "
            "collide with a service's own identity (the auth sidecar writes "
            f"var/spool/{AUTH_SIDECAR_AUDIT_IDENTITY}/, worker <n> writes "
            f"var/spool/{DISPATCH_WORKER_SERVICE_PREFIX}-<n>/, a queueserver writes "
            "var/spool/[<lane>-]queueserver/, a bridge writes "
            f"var/spool/{{{','.join(sorted(BRIDGE_IDENTITIES.values()))}}}/), the "
            f"history page's {HISTORY_SERVICE!r}, or the agent record's "
            f"{OPERATOR_IDENTITY!r} credential. Each user's container "
            "binds var/spool/<user>/ and var/state/<user>/ read-write, so such a "
            "user could read and write the spool and state of the component that "
            "records them. Rename the roster entry."
        )

    # fullmatch, not match: `$` also matches *before* a trailing newline, so
    # `match` would accept "alice\n" — which names a directory whose name ends
    # mid-line.
    unusable = [
        service["user"]
        for service in services
        if not USERNAME_CHARSET_RE.fullmatch(service["user"])
    ]
    if unusable:
        raise ValueError(
            f"modules.web_terminals.users {', '.join(repr(name) for name in unusable)} "
            f"must match {USERNAME_CHARSET_RE.pattern!r} because the name is the "
            "spool and state subdirectories' name in EVERY auth mode: each user's "
            "container binds var/spool/<user>/ and var/state/<user>/ read-write, so "
            "a name that is not one path segment ('..', 'a/b') mounts a directory "
            "outside those zones, and "
            "two names differing only in case ('alice', 'Alice') share one "
            "subdirectory on a case-insensitive host filesystem. Rename the roster "
            "entry."
        )


def _check_roster_control_identities(raw_users: Any, *, claim: str = "") -> None:
    """Fail-closed render gate: every roster ``control_identity`` ERROR refuses.

    ``control_identity`` is the account name the control system sees a card's
    writes arrive under. The rules are
    :func:`~osprey.deployment.web_terminals.roster.control_identity_problems`'s,
    the same builder lint reports its errors from, so render refuses exactly
    what lint calls an error: a value the container would refuse to apply, a
    value on a shared card, and one value carried by two different people.
    The collision warnings stay lint's alone.

    Reads the RAW roster rather than the resolved services, because the roster
    normalizer drops a non-string or empty value before any service entry
    exists — the refusal must see what the author wrote.

    A render-time refusal rather than a lint finding only, because lint is
    skippable (``--no-lint``) and the consequence is misattributed writes on
    the control system, not a cosmetic defect.

    Args:
        raw_users: ``modules.web_terminals.users`` as authored.
        claim: The configured OIDC claim, which decides whether subjects are
            compared case-insensitively. Empty compares exactly.

    Raises:
        ValueError: If any problem is found. The message lists every problem,
            each prefixed with its lint code.
    """
    problems = control_identity_problems(raw_users, claim=claim)
    if problems:
        raise ValueError("\n".join(f"{code}: {message}" for code, message in problems))


def _check_roster_charset(services: list[dict[str, Any]], auth_tls_ctx: dict[str, Any]) -> None:
    """Fail-closed render gate: with authentication on, every roster name must
    match the username charset.

    The charset is enforced in two other places, and a deployment can miss both:
    lint is skippable (``--no-lint``), and ``auth_credentials`` only runs on the
    password-mode deploy path. Nothing on the render path itself checked, so a
    name carrying ``&`` or ``?`` rendered an nginx auth location whose verify
    query held *two* user parameters
    (``/_osprey_auth/bob&user=alice`` -> ``...verify?user=bob&user=alice``) —
    the exact ambiguity per-user internal locations exist to prevent. Since the
    username is the authorization identity, an unusable one must stop the render
    rather than produce a seam whose meaning depends on how the sidecar's query
    parser breaks a tie.

    Scoped to the sidecar being active, deliberately — but no longer the only
    gate on the charset. Without a sidecar the username is a routing label
    rather than an authorization identity, so none of the reasoning above
    applies and this function returns; what still applies in that posture is
    that the name is a DIRECTORY, and
    :func:`_check_roster_audit_identities` refuses it there on those grounds and
    with that message. Two gates on one pattern because the *reason* to refuse
    differs by posture, and a refusal an operator cannot act on is a refusal
    they will work around.

    Args:
        services: The resolved per-user service entries (each with a ``user``).
        auth_tls_ctx: The parsed auth context (see :func:`_auth_tls_context`);
            ``sidecar_active`` decides, ``auth_method`` names the posture.

    Raises:
        ValueError: If the sidecar is active and any roster name is outside the
            charset. The message names every offender.
    """
    if not auth_tls_ctx["sidecar_active"]:
        return
    auth_method = auth_tls_ctx["auth_method"]
    # fullmatch, not match: `$` also matches *before* a trailing newline, so
    # `match` would accept "alice\n" — a name that then renders into an nginx
    # location key mid-directive.
    offenders = [
        service["user"]
        for service in services
        if not USERNAME_CHARSET_RE.fullmatch(service["user"])
    ]
    if offenders:
        raise ValueError(
            f"modules.web_terminals.users {', '.join(repr(name) for name in offenders)} "
            f"must match {USERNAME_CHARSET_RE.pattern!r} because "
            f"modules.web_terminals.auth.method is {auth_method!r}: an authenticated "
            "deployment makes the username the authorization identity, and it is "
            "rendered literally into an nginx location key and into the auth "
            "subrequest's ?user= value, where a name containing '&' or '?' would "
            "silently authorize a different user"
        )


def _check_roster_env_var_collisions(
    services: list[dict[str, Any]], auth_tls_ctx: dict[str, Any]
) -> None:
    """Fail-closed render gate: with authentication on, no two roster names may
    share one per-user env-var suffix.

    :func:`~osprey.services.auth_sidecar.roster_env.env_var_suffix` is total and
    lossy — ``alice-b`` and ``alice_b`` both key ``..._ALICE_B`` — so a colliding
    pair would share a single ``OSPREY_AUTH_PW_HASH_ALICE_B``: one user's
    password would open the other's terminal, which is the precise isolation
    this feature exists to establish.

    Caught here rather than only downstream because the downstream signals are
    both poor. Credential provisioning raises on the password-mode deploy path
    only, and in ``oidc`` mode the collision surfaces (if at all) as a
    whole-deployment 503 from the sidecar — an outage whose message says nothing
    about which two roster names caused it. Render time knows both names.

    Args:
        services: The resolved per-user service entries (each with a ``user``).
        auth_tls_ctx: The parsed auth context (see :func:`_auth_tls_context`);
            ``sidecar_active`` decides, ``auth_method`` names the posture.

    Raises:
        ValueError: If the sidecar is active and two or more names collide. The
            message names each colliding group and the suffix they share.
    """
    if not auth_tls_ctx["sidecar_active"]:
        return
    auth_method = auth_tls_ctx["auth_method"]
    collisions = env_var_suffix_collisions([service["user"] for service in services])
    if collisions:
        detail = "; ".join(
            f"{', '.join(repr(name) for name in names)} all key {suffix!r}"
            for suffix, names in collisions.items()
        )
        raise ValueError(
            f"modules.web_terminals.users collide on their per-user env-var suffix "
            f"({detail}) and modules.web_terminals.auth.method is {auth_method!r}: "
            "colliding names would share one OSPREY_AUTH_PW_HASH_* entry, so one "
            "user's password would open the other's terminal. Rename one of them"
        )


def _check_mcp_topology(web_terminals: dict[str, Any]) -> None:
    """Fail closed on any ``modules.web_terminals.mcp.topology`` value other than
    the one wired topology, ``per_container_stdio``.

    Only two of the framework's eight MCP servers (``channel-finder`` and
    ``facility-knowledge``) are safely shareable across a shared HTTP tier
    without per-user-state corruption — not enough to justify building and
    securing a whole shared tier. ``shared_http`` is therefore a *recognized
    but rejected* schema value: it lints as an ERROR and raises here at render
    time. See ``references/modules/web-terminals.md`` for the rationale.

    This check is scoped to the shared **framework**-MCP tier only. It has
    nothing to do with, and never rejects, a facility's own
    ``claude_code.servers`` custom ``url``/HTTP entries — those are a
    separate, already-supported path (resolved by
    :func:`osprey.registry.mcp.resolve_servers` into each project's own
    ``.mcp.json``) that this module never reads or touches.

    Args:
        web_terminals: The already-unwrapped ``modules.web_terminals`` dict.

    Raises:
        ValueError: If ``mcp.topology`` is set to anything other than
            ``per_container_stdio`` (including ``shared_http`` and any other
            unrecognized value).
    """
    mcp_cfg = as_dict(web_terminals.get("mcp"))
    topology = mcp_cfg.get("topology") or SUPPORTED_MCP_TOPOLOGY
    if topology != SUPPORTED_MCP_TOPOLOGY:
        raise ValueError(
            f"modules.web_terminals.mcp.topology {topology!r} is not wired yet for "
            "the shared framework-MCP tier; per_container_stdio is the only "
            "supported topology (a facility's own claude_code.servers custom "
            "`url` entries are a separate, already-supported path and are "
            "unaffected by this restriction)."
        )


#: Landing footer used when ``landing.footer`` is unset. A deployment that wants
#: no footer at all sets it to an empty string — absence means "we did not say",
#: which is different from "we said none".
_DEFAULT_LANDING_FOOTER = (
    "OSPREY multi-user web terminal stack. Experimental system. Proceed with caution."
)

#: Package-relative notice rendered when ``landing.notices`` is absent entirely.
#: Shipped inside the wheel so a config that says nothing about notices still
#: carries the safety copy; ``notices: []`` is how a deployment asks for none.
_PACKAGED_NOTICE = "notices/working-safely.md"

#: Markdown extensions enabled for notice documents. Deliberately empty: notices
#: are prose with headings, lists and emphasis, and every extension is another
#: syntax a facility author has to know about before their file renders the way
#: they meant it to.
_NOTICE_MD_EXTENSIONS: list[str] = []


def _notice_slug(stem: str) -> str:
    """Element id for a notice, derived from its filename stem.

    Gives each section a stable deep-link (``…/#local-procedures``) so an
    operator can be pointed at one notice rather than at the page.
    """
    slug = re.sub(r"[^a-z0-9]+", "-", stem.lower()).strip("-")
    return slug or "notice"


def _split_notice(text: str, fallback_title: str) -> tuple[str, str]:
    """Split a notice document into its ``<summary>`` label and its body.

    The document's leading ``# H1`` is the label, so adding a notice needs no
    config beyond the path — the file names itself. A document with no H1 keeps
    all of its text as body and falls back to the filename-derived title, which
    is wrong-looking enough to be noticed without dropping content.
    """
    lines = text.lstrip("\n").splitlines()
    if lines and lines[0].startswith("# "):
        return lines[0][2:].strip(), "\n".join(lines[1:])
    return fallback_title, text


def _render_notice(text: str, *, stem: str) -> dict[str, str]:
    """Convert one notice document to the template's notice shape."""
    import markdown as md

    title, body = _split_notice(text, stem.replace("-", " ").replace("_", " ").strip())
    return {
        "id": _notice_slug(stem),
        "title": title,
        # HTML by construction, so landing.html.j2 emits it with `|safe`. The
        # author of a notice already controls config.yml, so this is not a trust
        # boundary being crossed — but it IS the one value on the page that is
        # not escaped, which is why notices are files a deployment opts into
        # rather than strings anything else can reach.
        "body_html": md.markdown(body, extensions=_NOTICE_MD_EXTENSIONS),
    }


def _packaged_notice() -> dict[str, str]:
    """The shipped default notice, read from package data."""
    notice_path = files("osprey").joinpath(_TEMPLATE_PACKAGE_PATH, _PACKAGED_NOTICE)
    return _render_notice(
        notice_path.read_text(encoding="utf-8"),
        stem=PurePosixPath(_PACKAGED_NOTICE).stem,
    )


def _build_notices(landing_cfg: dict[str, Any], root: dict[str, Any]) -> list[dict[str, str]]:
    """Build the landing page's collapsible notice sections.

    Three cases, deliberately distinct:

    * ``notices`` absent — render the packaged default, so a config that says
      nothing still ships the safety copy.
    * ``notices: []`` — render none. The deployment said so explicitly.
    * ``notices: [path, ...]`` — render those, in order. A listed path that does
      not exist is SKIPPED and reported by :mod:`.lint`, never silently replaced
      with the packaged default: substituting OSPREY's safety text for a
      facility's missing ``local-procedures.md`` would be worse than a gap.
    """
    if "notices" not in landing_cfg:
        return [_packaged_notice()]

    raw = landing_cfg.get("notices")
    if not isinstance(raw, list):
        return []

    repo_root = resolve_repo_root(root)
    notices: list[dict[str, str]] = []
    for entry in raw:
        if not isinstance(entry, str) or not entry.strip():
            continue
        doc = repo_root / entry
        if not doc.is_file():
            continue
        notices.append(_render_notice(doc.read_text(encoding="utf-8"), stem=doc.stem))
    return notices


def _landing_footer(landing_cfg: dict[str, Any]) -> str:
    """The landing footer line. Absent means the shipped default; empty means none."""
    footer = landing_cfg.get("footer")
    if footer is None:
        return _DEFAULT_LANDING_FOOTER
    return str(footer)
