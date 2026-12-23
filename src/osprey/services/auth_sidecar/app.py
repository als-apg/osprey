"""Auth sidecar FastAPI application factory.

One process per multi-user deployment, sitting beside nginx: it answers the
``auth_request`` subrequest for every ``/u/<user>/`` location and serves the
login flow at ``/auth/*``. Served as ``uvicorn
osprey.services.auth_sidecar.app:create_app --factory``.

**Everything it needs arrives as environment.** The compose service reads the
non-secret settings from the rendered ``modules.web_terminals.auth`` stanza and
the secrets from ``.env.auth`` (0600, sidecar-only ``env_file``); nothing is
read from ``config.yml`` here and no credential ever enters a rendered
artifact. :class:`AuthSettings` is the single parser for that surface — routes
read ``request.app.state.settings`` (or depend on :func:`get_settings`) rather
than reaching into :data:`os.environ` themselves. The shared per-process
objects are built here for the same reason — the session codec
(:func:`get_session_codec`), the revocation store
(:func:`get_revocation_store`), the login-attempt throttle
(:func:`get_attempt_throttle`) and the audit-ledger window
(:func:`get_audit_throttle`). Each only means anything if every route touches
the same instance: four differently-parameterised codecs (or four clocks) let
expiries disagree, a second revocation store is a logout nothing checks, and a
second throttle counts every attempt as the first. The login throttle is built
from the deployment's settings. The last two are the same class and never the
same object, for the opposite reason — see :func:`get_audit_throttle`. Anything
else shared across routes belongs here too, on the same pattern — built once in
the factory, reached through an accessor.

Per-user values are keyed by
:func:`~osprey.services.auth_sidecar.roster_env.env_var_suffix` — the one
definition of the username→env-var mapping, shared with credential
provisioning and lint so a password can never be keyed one way at mint time and
another at verify time.

**Fail closed, but still answer the healthcheck.** A misconfigured sidecar must
lock people out rather than let them in, so :func:`create_app` never raises:
the app starts, ``/health`` reports ``configured: false``, and every other path
— routes that do not exist yet included, over HTTP and websockets alike — is
refused by :class:`ConfigurationGuard` before it runs. That ordering is
deliberate: a route author cannot forget to declare the check, because the
check does not live in the routes.

**Session middleware is pinned here, not defaulted.** Authlib's Starlette
client keeps its OIDC ``state``/``nonce`` in a Starlette session, whose defaults
(14-day lifetime, ``path=/``, no ``Secure``) are all wrong for a
short-lived cross-site handshake artifact. The pins live next to the settings
that feed them; see :data:`STATE_COOKIE_NAME` and friends. It is installed only
when a real state secret was minted — never under a stand-in key, so a missing
secret surfaces as a loud error at the first line that touches a session rather
than as cookies signed by a key that dies with the process.
"""

from __future__ import annotations

import json
import logging
import math
import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from importlib import import_module
from typing import Any, Literal, TypedDict

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from starlette.middleware.sessions import SessionMiddleware
from starlette.types import ASGIApp, Receive, Scope, Send

from osprey.config_guards import is_positive_int

# The session-lifetime default is defined once, in the stdlib-only web_auth
# module; the terminal cookie and this sidecar share it.
from osprey.interfaces.web_auth import DEFAULT_SESSION_LIFETIME

from .identity_headers import same_domain, same_identity
from .methods import METHOD_OIDC, METHOD_PASSWORD, SUPPORTED_METHODS
from .passwords import stored_hash_problem
from .revocation import STATE_DIR_ENV, RevocationStore, state_directory
from .roster_env import (
    HISTORY_ALL,
    HISTORY_ORIGIN_VAR,
    PW_HASH_VAR_PREFIX,
    READER_SUBJECT_VAR_PREFIX,
    READERS_VAR,
    ROLE_HISTORY_VAR_PREFIX,
    ROSTER_HISTORY_VAR_PREFIX,
    ROSTER_LABEL_VAR_PREFIX,
    env_var_suffix,
    env_var_suffix_collisions,
)
from .sessions import SessionCodec
from .throttle import (
    DEFAULT_FORGET_AFTER,
    DEFAULT_INITIAL_DELAY,
    DEFAULT_MAX_DELAY,
    DEFAULT_MULTIPLIER,
    THROTTLE_DEFAULTS,
    AttemptThrottle,
    throttle_problems,
)

logger = logging.getLogger(__name__)

SERVICE_NAME = "auth-sidecar"
"""Reported by ``/health``; matches the compose service's name suffix."""

HEALTH_PATH = "/health"
"""The one path :class:`ConfigurationGuard` lets through unconfigured.

nginx never proxies it — it exists for the container healthcheck and for
``osprey up``'s post-up smoke check, both of which talk to the sidecar's own
port directly.
"""

# ``SUPPORTED_METHODS`` is imported above from ``methods.py``, the leaf module
# the recheck route shares it with. ``none`` is a supported *deployment*
# posture (see ``render.py``'s ``SUPPORTED_AUTH_METHODS``) but not a supported
# sidecar mode: with auth off there is no sidecar in the compose file at all,
# so a sidecar that finds ``OSPREY_AUTH_METHOD=none`` has been mis-wired and
# refuses everything.

# --- OIDC state cookie (Starlette SessionMiddleware) -------------------------
# Pinned, never configurable: this cookie carries only the in-flight OIDC
# handshake state, and every attribute below is a security property of that
# handshake rather than a facility preference.

STATE_COOKIE_NAME = "osprey_auth_state"
"""Distinct from the auth session cookie, so logout/rotation never disturb it."""

STATE_COOKIE_PATH = "/auth"
"""The only prefix the handshake runs under — the cookie is never sent to
``/u/<user>/`` or to the verify subrequest."""

STATE_COOKIE_MAX_AGE = 300
"""Seconds. An abandoned handshake expires in minutes, not Starlette's 14 days."""

STATE_COOKIE_SAME_SITE: Literal["lax", "strict", "none"] = "lax"
"""``lax`` (not ``strict``): the IdP redirects back with a top-level GET, which
``strict`` would strip the cookie from."""

# --- Environment variable names ---------------------------------------------

ENV_METHOD = "OSPREY_AUTH_METHOD"
ENV_SESSION_SECRET = "OSPREY_AUTH_SESSION_SECRET"  # noqa: S105 -- names an environment variable, holds no secret
ENV_STATE_SECRET = "OSPREY_AUTH_STATE_SECRET"  # noqa: S105 -- names an environment variable, holds no secret
ENV_SESSION_LIFETIME = "OSPREY_AUTH_SESSION_LIFETIME"
ENV_THROTTLE_INITIAL_DELAY = "OSPREY_AUTH_THROTTLE_INITIAL_DELAY"
ENV_THROTTLE_MULTIPLIER = "OSPREY_AUTH_THROTTLE_MULTIPLIER"
ENV_THROTTLE_MAX_DELAY = "OSPREY_AUTH_THROTTLE_MAX_DELAY"
ENV_THROTTLE_FORGET_AFTER = "OSPREY_AUTH_THROTTLE_FORGET_AFTER"
ENV_TLS_ENABLED = "OSPREY_AUTH_TLS_ENABLED"
ENV_EXTERNAL_ORIGIN = "OSPREY_AUTH_EXTERNAL_ORIGIN"
ENV_USERS = "OSPREY_AUTH_USERS"

_THROTTLE_ENV: dict[str, str] = {
    "initial_delay": ENV_THROTTLE_INITIAL_DELAY,
    "multiplier": ENV_THROTTLE_MULTIPLIER,
    "max_delay": ENV_THROTTLE_MAX_DELAY,
    "forget_after": ENV_THROTTLE_FORGET_AFTER,
}
"""Each login-throttle parameter, keyed by its ``AttemptThrottle`` keyword, to its variable."""


class ThrottleParameters(TypedDict):
    """The login throttle's settings, keyed by ``AttemptThrottle`` keyword."""

    initial_delay: float
    multiplier: float
    max_delay: float
    forget_after: float


ENV_LANDING_CONTEXT = "OSPREY_AUTH_LANDING_CONTEXT"
"""Where the landing page's build-time context sits inside the container.

Set only when the deployment renders ``landing.visibility: signed_in``: the
build writes the context the static landing page was rendered from (groups,
notices, footer, theme) to a file it mounts read-only, and names that file
here. Its presence is the switch. Unset, the sidecar serves no landing page and
the card logins answer as they always have.
"""


ENV_WEB_THEME = "OSPREY_WEB_THEME"
ENV_WEB_APP_NAME = "OSPREY_WEB_APP_NAME"
"""What the login page wears, in the deployment's own vocabulary.

The two names the per-user terminals already read, deliberately reused rather
than given ``OSPREY_AUTH_`` spellings of their own: they carry the deployment's
``web.theme`` and facility name, not an auth setting, and a second spelling for
one page would be a second thing to keep in step. Both are optional — unset
leaves the login page on the framework palette and shows the wordmark alone.
"""

ENV_OIDC_ISSUER = "OSPREY_AUTH_OIDC_ISSUER"
ENV_OIDC_CLIENT_ID_ENV = "OSPREY_AUTH_OIDC_CLIENT_ID_ENV"
ENV_OIDC_CLIENT_SECRET_ENV = "OSPREY_AUTH_OIDC_CLIENT_SECRET_ENV"  # noqa: S105 -- names an environment variable, holds no secret
ENV_OIDC_CLAIM = "OSPREY_AUTH_OIDC_CLAIM"
ENV_OIDC_SCOPES = "OSPREY_AUTH_OIDC_SCOPES"
"""Space-separated scopes to request at the authorization endpoint.

Set from the rendered ``modules.web_terminals.auth.oidc.scopes``. Absent means
the sidecar's own :data:`~osprey.services.auth_sidecar.app.DEFAULT_OIDC_SCOPES`
apply, so the default lives in one place."""
ENV_OIDC_CLAIMS_IN_ID_TOKEN = "OSPREY_AUTH_OIDC_CLAIMS_IN_ID_TOKEN"  # noqa: S105 -- names an environment variable, holds no secret
"""Whether to ask the IdP, in so many words, to put our claims in the ID token.

Set from the rendered ``modules.web_terminals.auth.oidc.claims_in_id_token``.
Off unless a deployment turns it on, because it is a request parameter many
providers do not implement and one of them may reject the whole authorization
request for carrying it.

The reason it exists: OIDC Core §5.4 lets a provider serve scope-requested
claims from **UserInfo** rather than in the ID token, and a strict reading of it
(Connect2id, for one) does exactly that. This sidecar reads the identity only
from the signed ID token and never calls UserInfo — deliberately, see
:mod:`osprey.services.auth_sidecar.routes.oidc` — so against such a provider
``scopes`` alone yields a token with no identity claim in it and every login is
refused. Turning this on adds the OIDC ``claims`` request parameter naming the
claims this deployment actually reads, which is the spec's own way to ask for
them in the ID token.
"""
ENV_OIDC_SUBJECT_PREFIX = "OSPREY_AUTH_OIDC_SUBJECT_"
"""Per-user expected IdP identity: ``OSPREY_AUTH_OIDC_SUBJECT_<SUFFIX>``."""

ENV_ROSTER_ACCESS_PREFIX = "OSPREY_AUTH_ROSTER_ACCESS_"
"""Per-user access rule: ``OSPREY_AUTH_ROSTER_ACCESS_<SUFFIX>``. The ``ROSTER_``
infix matches ``OSPREY_AUTH_ROSTER_ROLE_``: both describe the roster entry
itself rather than a credential belonging to the user.

The value carries a set of principals — :data:`ACCESS_SELF`,
:data:`ACCESS_ROSTER`, ``user:<id>`` and ``domain:<d>`` — spelled as a JSON
array, or as one of the two shorthands in :data:`ACCESS_LITERALS`. An absent
variable is owner-only, which is what nearly every roster entry carries."""

ACCESS_SELF = "self"
"""Principal admitting the roster entry's own user."""

ACCESS_ROSTER = "roster"
"""Principal admitting every authenticated roster user.

The whole content of the ``any`` shorthand, which is one spelling of this one
principal rather than a rule of its own.
"""

ACCESS_USER_PREFIX = "user:"
"""Prefix of a principal naming one asserted identity: ``user:carol@example.org``."""

ACCESS_DOMAIN_PREFIX = "domain:"
"""Prefix of a principal naming an identity domain: ``domain:example.org``."""

OWNER_ONLY: frozenset[str] = frozenset({ACCESS_SELF})
"""The resolved set of an unshared card, and the reading an absent variable gets."""

WHOLE_ROSTER: frozenset[str] = frozenset({ACCESS_ROSTER})
"""The resolved set the literal ``any`` spells."""

NOBODY: frozenset[str] = frozenset()
"""The fail-closed reading of a malformed access value — no principal at all.

Deliberately *not* :data:`OWNER_ONLY`: an unreadable rule must not quietly
degrade into a working private card, because then nothing surfaces the typo.
An empty set admits nobody, the owner included, so the card is visibly unusable
until the operator fixes the variable the warning names.
"""

ACCESS_LITERALS: Mapping[str, frozenset[str]] = {
    "own": OWNER_ONLY,
    "any": WHOLE_ROSTER,
}
"""The two authored shorthands that cross the wire as literals rather than JSON."""

_ACCESS_PREFIXES = (ACCESS_USER_PREFIX, ACCESS_DOMAIN_PREFIX)
_ACCESS_VALUE_LOG_LIMIT = 80

DEFAULT_OIDC_CLIENT_ID_ENV = "OSPREY_AUTH_OIDC_CLIENT_ID"
DEFAULT_OIDC_CLIENT_SECRET_ENV = "OSPREY_AUTH_OIDC_CLIENT_SECRET"  # noqa: S105 -- names an environment variable, holds no secret
DEFAULT_OIDC_CLAIM = "sub"

DEFAULT_OIDC_SCOPES = ("openid", "profile", "email")
"""Scopes requested at the authorization endpoint when a deployment names none.

``openid`` is what makes this OIDC rather than bare OAuth2 (it is also what
makes Authlib generate and check a nonce). ``profile`` and ``email`` are asked
for because the claim a facility maps onto a roster user is commonly
``preferred_username`` or ``email``, and a claim that was never requested is
simply absent from the token — which the callback reads as "deny". A facility
whose IdP publishes the identity claim under some other scope authors the list
it needs through ``modules.web_terminals.auth.oidc.scopes``."""

REQUIRED_OIDC_SCOPE = "openid"
"""The one scope a deployment may not drop.

Without it the IdP issues no ID token, so there is nothing for the nonce and
audience checks to run against and every identity guarantee this sidecar rests
on is gone. A list that omits it is refused in
:meth:`AuthSettings.missing_requirements` rather than silently repaired."""

_TRUE_VALUES = frozenset({"1", "true", "yes", "on"})
_FALSE_VALUES = frozenset({"0", "false", "no", "off"})

# Route modules included when they exist, in this order. Each is expected to
# expose a module-level ``router``. A name that has not landed yet is skipped —
# and *only* that case is skipped: an ImportError raised from inside a module
# that does exist propagates, so a broken route can never degrade into a
# silently missing one.
_ROUTE_MODULES = ("verify", "history", "login", "logout", "oidc", "entry", "home")
_ROUTES_PACKAGE = f"{__package__}.routes"


def _flag(raw: str | None, default: bool = False) -> bool:
    """Read an env flag; anything unrecognised falls back to ``default``."""
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() in _TRUE_VALUES


def _is_unrecognized_flag(raw: str | None) -> bool:
    """Whether ``raw`` is a non-empty value :func:`_flag` does not understand.

    ``OSPREY_AUTH_TLS_ENABLED=maybe`` reads as false, which silently downgrades
    the ``Secure`` attribute on both cookies — the deployment believes it is
    serving TLS and the cookies say otherwise. The value is still treated as
    false (guessing "they probably meant yes" would be worse), but the caller
    warns loudly rather than letting the typo pass unremarked.
    """
    if raw is None or not raw.strip():
        return False
    return raw.strip().lower() not in (_TRUE_VALUES | _FALSE_VALUES)


def _positive_int(raw: str | None, default: int) -> int:
    """Read a positive int from the environment, falling back to ``default``.

    What counts as positive is
    :func:`osprey.config_guards.is_positive_int`'s definition, shared with
    every other surface that reads an integer config value.

    This parser falls back rather than refusing, so a typo does not stop the
    sidecar from coming up. The surface that refuses is the codec check: a
    lifetime the session codec cannot be built from is reported as unservable
    with ``OSPREY_AUTH_SESSION_LIFETIME`` named.
    """
    try:
        value = int(str(raw).strip())
    except (TypeError, ValueError):
        return default
    return value if is_positive_int(value) else default


def _throttle_number(raw: str | None, default: float) -> float:
    """Read one login-throttle parameter from the environment.

    Blank, absent, unparseable or non-finite gives ``default``, so a hand-edited
    value never stops the sidecar from coming up; the startup log names it.
    Range is not judged here: :meth:`AuthSettings.missing_requirements` holds
    the four values to :func:`~osprey.services.auth_sidecar.throttle.throttle_problems`.
    """
    if raw is None or not raw.strip():
        return default
    try:
        value = float(raw.strip())
    except ValueError:
        return default
    return value if math.isfinite(value) else default


def _logged_value(value: str) -> str:
    """A bounded, escape-safe rendering of an env value for a warning line.

    ``repr`` so a value carrying newlines cannot forge extra log records, and
    truncated because an operator only needs to recognise which value is meant
    — the whole of a pathological one belongs in neither the log nor memory.
    """
    if len(value) <= _ACCESS_VALUE_LOG_LIMIT:
        return repr(value)
    return f"{value[:_ACCESS_VALUE_LOG_LIMIT]!r} (truncated)"


def _is_access_principal(member: object) -> bool:
    """Whether ``member`` is spelled like a principal this wire format carries.

    Shape only. The render normalizes the members (``user:`` byte-exact, a
    ``domain:`` ASCII-lower-cased) and the sidecar deliberately does not fold
    them a second time — two normalizers are two chances to disagree about what
    a card admits.
    """
    if not isinstance(member, str):
        return False
    if member in (ACCESS_SELF, ACCESS_ROSTER):
        return True
    return any(member.startswith(p) and len(member) > len(p) for p in _ACCESS_PREFIXES)


def _access_principals(raw: str | None, var: str) -> frozenset[str]:
    """Read one ``OSPREY_AUTH_ROSTER_ACCESS_<SUFFIX>`` value into a principal set.

    Three shapes cross the wire, matching what the render emits: absent or
    empty (owner-only, the shape almost every roster has), the literals ``any``
    and ``own``, and otherwise a compact JSON array of principals.

    Never raises. A value that is none of those warns and degrades to
    :data:`NOBODY` — see that constant for why the degraded reading is an empty
    set rather than an owner-only one, and :meth:`AuthSettings.from_env` for why
    a parser in this process cannot afford to fail loudly.

    Args:
        raw: The raw environment value, or ``None`` when the variable is unset.
        var: The variable's full name, for the warning line.

    Returns:
        The principals admitted to the entry's terminal.
    """
    value = (raw or "").strip()
    if not value:
        return OWNER_ONLY
    literal = ACCESS_LITERALS.get(value)
    if literal is not None:
        return literal

    try:
        parsed = json.loads(value)
    except (ValueError, RecursionError):
        # ``RecursionError`` and not only ``ValueError``: CPython's decoder
        # recurses per nesting level, so a value of a hundred thousand open
        # brackets exhausts the stack rather than reporting bad syntax. It is
        # still just an unreadable value, and it must not be the one input that
        # takes the sidecar down on the way up.
        logger.warning(
            "%s is neither a known access literal nor readable as JSON (%s): the entry "
            "admits nobody until it is fixed",
            var,
            _logged_value(value),
        )
        return NOBODY
    if not isinstance(parsed, list) or not parsed:
        logger.warning(
            "%s is not a non-empty JSON array of principals (%s): the entry admits "
            "nobody until it is fixed",
            var,
            _logged_value(value),
        )
        return NOBODY
    if not all(_is_access_principal(member) for member in parsed):
        logger.warning(
            "%s names something that is not a %r/%r/%r/%r principal (%s): the entry "
            "admits nobody until it is fixed",
            var,
            ACCESS_SELF,
            ACCESS_ROSTER,
            ACCESS_USER_PREFIX,
            ACCESS_DOMAIN_PREFIX,
            _logged_value(value),
        )
        return NOBODY
    return frozenset(parsed)


def _is_history_all(raw: str | None) -> bool:
    """Whether a history carrier's value is ``all``; anything else is ``own``."""
    return (raw or "").strip().lower() == HISTORY_ALL


def _roster(raw: str | None) -> tuple[str, ...]:
    """Parse the comma-separated roster, dropping blanks and repeats.

    Order is preserved: it is the roster's declaration order, which the login
    page reuses.
    """
    seen: list[str] = []
    for chunk in (raw or "").split(","):
        name = chunk.strip()
        if name and name not in seen:
            seen.append(name)
    return tuple(seen)


@dataclass(frozen=True)
class AuthSettings:
    """The sidecar's whole configuration surface, parsed once at startup.

    Built by :meth:`from_env` and cached on ``app.state.settings``. Frozen: the
    values are read at process start and a change to any of them (a rotated
    password above all) reaches the sidecar only through a container
    force-recreate, because compose bakes ``env_file`` content at container
    *creation*. Reading the environment lazily per request would suggest a
    liveness this deployment does not have.

    **Every secret-bearing field is excluded from the generated ``repr``.** A
    dataclass repr is one ``logger.debug("settings=%s", settings)``, one
    unhandled traceback frame, or one debugger session away from printing the
    session signing key into a log aggregator. The values are still readable as
    attributes by code that needs them; they simply never render by accident.
    The variable *names* (``oidc_client_id_var``) and the OIDC subject map stay
    visible — those are configuration, not credentials, and are exactly what an
    operator needs to see when diagnosing a lockout.

    Attributes:
        method: ``password`` or ``oidc``. Any other value — including the
            ``none`` posture, which means no sidecar should be running at all —
            leaves the app unconfigured and refusing.
        session_secret: Signing key for the auth session cookie. Empty when
            unset, which is a refusal condition.
        state_secret: Signing key for the OIDC state cookie, kept separate from
            ``session_secret`` so the short-lived handshake artifact and the
            long-lived session never share a key.
        session_lifetime: How long an unlocked-user entry stays valid, seconds.
        tls_enabled: Whether the public origin is HTTPS. Drives the ``Secure``
            attribute on both cookies.
        external_origin: Scheme://host[:port] the browser reaches nginx on,
            derived once at render time and shared with the landing page. The
            OIDC ``redirect_uri`` is built from it.
        users: Roster usernames, in declaration order.
        password_hashes: ``{username: stored hash}`` for the roster users that
            have one. A roster user with no entry is absent, never empty-string
            keyed — :meth:`password_hash` returns ``None`` and the caller denies.
        oidc_issuer: Discovery issuer URL, or ``None``.
        oidc_client_id: The OIDC client id itself, resolved through the
            indirection described in :meth:`from_env`.
        oidc_client_secret: Likewise the client secret.
        oidc_client_id_var: The env-var name the client id was read from — the
            resolved name, not the default, so a refusal message points at the
            variable this deployment actually uses.
        oidc_client_secret_var: Likewise for the client secret.
        oidc_claim: Which ID-token claim carries the identity to map onto a
            roster user.
        oidc_claims_in_id_token: Whether the authorization request carries an
            OIDC ``claims`` parameter asking for the claims this deployment
            reads to be delivered in the ID token. See
            :data:`ENV_OIDC_CLAIMS_IN_ID_TOKEN` for why a deployment needs it.
        oidc_subjects: ``{username: expected claim value}`` from the roster.
        web_theme: The deployment's ``web.theme`` value — a family or a
            concrete theme id — for the login page to resolve through the design
            system. Empty when unset, and the page then wears the framework
            default.
        web_app_name: The facility name shown above the login page's wordmark.
            Empty when the deployment names none.
        landing_context_path: The landing context file named by
            :data:`ENV_LANDING_CONTEXT`, or ``""`` when the landing page is
            public. Non-empty means the landing page sits behind sign-in.
        throttle_initial_delay: The login throttle's first window after a
            wrong password, seconds; the audit-ledger window does not read it.
        throttle_multiplier: The login throttle's growth factor per further
            failure; the audit-ledger window does not read it.
        throttle_max_delay: The login throttle's window ceiling, seconds; the
            audit-ledger window does not read it.
        throttle_forget_after: The login throttle's quiet period after which a
            user's escalation is discarded, seconds; the audit-ledger window
            does not read it.
        roster_access: ``{username: admitted principals}`` for every roster
            user, as :func:`_access_principals` read the entry's
            ``OSPREY_AUTH_ROSTER_ACCESS_<SUFFIX>``. :data:`OWNER_ONLY` for the
            entries that carry no rule, which is nearly all of them; an empty
            set for one whose rule could not be read, which admits nobody. Use
            :meth:`access` rather than the mapping, so a name off the roster
            answers as an unshared card instead of raising.
        roster_labels: ``{card name: title}`` for every roster card whose
            ``OSPREY_AUTH_ROSTER_LABEL_<SUFFIX>`` is non-blank — the shared app
            cards, titled by the app's ``name:``. Use :meth:`label`, which
            answers the card's own name for every other card.
        history_origin: The origin the history page is served on,
            ``scheme://host[:port]``, or ``""`` when this deployment serves no
            history page. A login may return to an absolute URL under its
            ``/history/`` path and nowhere else off this origin.
        history_all_users: Roster users whose own entry says ``history: all``.
        history_all_roles: :func:`~osprey.services.auth_sidecar.roster_env.env_var_suffix`
            of every role marked ``history: all``. Read through
            :meth:`role_history_all`.
        readers: Every configured agent-record reader's name, in config order.
        reader_subjects: ``{reader: IdP identity}`` for the readers that sign in
            through the provider without a roster entry.
    """

    method: str = "none"
    session_secret: str = field(default="", repr=False)
    state_secret: str = field(default="", repr=False)
    session_lifetime: int = DEFAULT_SESSION_LIFETIME
    tls_enabled: bool = False
    external_origin: str = ""
    users: tuple[str, ...] = ()
    password_hashes: Mapping[str, str] = field(default_factory=dict, repr=False)
    oidc_issuer: str | None = None
    oidc_client_id: str = ""
    oidc_client_secret: str = field(default="", repr=False)
    oidc_client_id_var: str = DEFAULT_OIDC_CLIENT_ID_ENV
    oidc_client_secret_var: str = DEFAULT_OIDC_CLIENT_SECRET_ENV
    oidc_claim: str = DEFAULT_OIDC_CLAIM
    oidc_scopes: tuple[str, ...] = DEFAULT_OIDC_SCOPES
    oidc_claims_in_id_token: bool = False
    oidc_subjects: Mapping[str, str] = field(default_factory=dict)
    roster_access: Mapping[str, frozenset[str]] = field(default_factory=dict)
    roster_labels: Mapping[str, str] = field(default_factory=dict)
    history_origin: str = ""
    history_all_users: frozenset[str] = frozenset()
    history_all_roles: frozenset[str] = frozenset()
    readers: tuple[str, ...] = ()
    reader_subjects: Mapping[str, str] = field(default_factory=dict)
    web_theme: str = ""
    web_app_name: str = ""
    landing_context_path: str = ""
    throttle_initial_delay: float = DEFAULT_INITIAL_DELAY
    throttle_multiplier: float = DEFAULT_MULTIPLIER
    throttle_max_delay: float = DEFAULT_MAX_DELAY
    throttle_forget_after: float = DEFAULT_FORGET_AFTER

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> AuthSettings:
        """Parse settings out of ``env`` (default :data:`os.environ`).

        Never raises: a malformed value falls back to its default and shows up
        as a refusal in :meth:`missing_requirements`, because a sidecar that
        dies on import is a sidecar whose healthcheck cannot explain why
        everyone is locked out.

        The OIDC client credentials are read through one level of indirection:
        the config names the *variable* holding each credential
        (``OSPREY_AUTH_OIDC_CLIENT_ID_ENV``, defaulting to
        :data:`DEFAULT_OIDC_CLIENT_ID_ENV`), and the credential itself lives in
        ``.env.auth`` under that name. A facility that already ships its IdP
        client id under its own variable name therefore does not have to
        duplicate it.

        Args:
            env: Environment mapping to read. Defaults to the process
                environment.

        Returns:
            The parsed settings.
        """
        source: Mapping[str, str] = os.environ if env is None else env

        # Scopes cross the wire the way OAuth spells them: one space-separated
        # string. An entirely blank value is "the deployment named none", which
        # takes the sidecar's own default; a non-blank list is taken verbatim,
        # `openid` included or not, so that `missing_requirements` can refuse a
        # list missing it instead of this parser quietly putting it back.
        oidc_scopes = tuple((source.get(ENV_OIDC_SCOPES) or "").split()) or DEFAULT_OIDC_SCOPES

        users = _roster(source.get(ENV_USERS))
        password_hashes: dict[str, str] = {}
        oidc_subjects: dict[str, str] = {}
        roster_access: dict[str, frozenset[str]] = {}
        roster_labels: dict[str, str] = {}
        for user in users:
            suffix = env_var_suffix(user)
            stored = (source.get(f"{PW_HASH_VAR_PREFIX}{suffix}") or "").strip()
            if stored:
                password_hashes[user] = stored
            subject = (source.get(f"{ENV_OIDC_SUBJECT_PREFIX}{suffix}") or "").strip()
            if subject:
                oidc_subjects[user] = subject
            access_var = f"{ENV_ROSTER_ACCESS_PREFIX}{suffix}"
            roster_access[user] = _access_principals(source.get(access_var), access_var)
            label = (source.get(f"{ROSTER_LABEL_VAR_PREFIX}{suffix}") or "").strip()
            if label:
                roster_labels[user] = label
        history_all_users = frozenset(
            user
            for user in users
            if _is_history_all(source.get(f"{ROSTER_HISTORY_VAR_PREFIX}{env_var_suffix(user)}"))
        )
        history_all_roles = frozenset(
            name[len(ROLE_HISTORY_VAR_PREFIX) :]
            for name, value in source.items()
            if name.startswith(ROLE_HISTORY_VAR_PREFIX)
            and len(name) > len(ROLE_HISTORY_VAR_PREFIX)
            and _is_history_all(value)
        )
        readers = _roster(source.get(READERS_VAR))
        reader_subjects: dict[str, str] = {}
        for reader in readers:
            suffix = env_var_suffix(reader)
            reader_subject = (source.get(f"{READER_SUBJECT_VAR_PREFIX}{suffix}") or "").strip()
            if reader_subject:
                reader_subjects[reader] = reader_subject

        client_id_var = (
            source.get(ENV_OIDC_CLIENT_ID_ENV) or ""
        ).strip() or DEFAULT_OIDC_CLIENT_ID_ENV
        client_secret_var = (
            source.get(ENV_OIDC_CLIENT_SECRET_ENV) or ""
        ).strip() or DEFAULT_OIDC_CLIENT_SECRET_ENV

        return cls(
            method=(source.get(ENV_METHOD) or "none").strip().lower() or "none",
            session_secret=(source.get(ENV_SESSION_SECRET) or "").strip(),
            state_secret=(source.get(ENV_STATE_SECRET) or "").strip(),
            session_lifetime=_positive_int(
                source.get(ENV_SESSION_LIFETIME), DEFAULT_SESSION_LIFETIME
            ),
            tls_enabled=_flag(source.get(ENV_TLS_ENABLED)),
            external_origin=(source.get(ENV_EXTERNAL_ORIGIN) or "").strip().rstrip("/"),
            users=users,
            password_hashes=password_hashes,
            oidc_issuer=(source.get(ENV_OIDC_ISSUER) or "").strip() or None,
            oidc_client_id=(source.get(client_id_var) or "").strip(),
            oidc_client_secret=(source.get(client_secret_var) or "").strip(),
            oidc_client_id_var=client_id_var,
            oidc_client_secret_var=client_secret_var,
            oidc_claim=(source.get(ENV_OIDC_CLAIM) or "").strip() or DEFAULT_OIDC_CLAIM,
            oidc_scopes=oidc_scopes,
            oidc_claims_in_id_token=_flag(source.get(ENV_OIDC_CLAIMS_IN_ID_TOKEN)),
            oidc_subjects=oidc_subjects,
            roster_access=roster_access,
            roster_labels=roster_labels,
            history_origin=(source.get(HISTORY_ORIGIN_VAR) or "").strip().rstrip("/"),
            history_all_users=history_all_users,
            history_all_roles=history_all_roles,
            readers=readers,
            reader_subjects=reader_subjects,
            web_theme=(source.get(ENV_WEB_THEME) or "").strip(),
            web_app_name=(source.get(ENV_WEB_APP_NAME) or "").strip(),
            landing_context_path=(source.get(ENV_LANDING_CONTEXT) or "").strip(),
            throttle_initial_delay=_throttle_number(
                source.get(ENV_THROTTLE_INITIAL_DELAY), DEFAULT_INITIAL_DELAY
            ),
            throttle_multiplier=_throttle_number(
                source.get(ENV_THROTTLE_MULTIPLIER), DEFAULT_MULTIPLIER
            ),
            throttle_max_delay=_throttle_number(
                source.get(ENV_THROTTLE_MAX_DELAY), DEFAULT_MAX_DELAY
            ),
            throttle_forget_after=_throttle_number(
                source.get(ENV_THROTTLE_FORGET_AFTER), DEFAULT_FORGET_AFTER
            ),
        )

    @property
    def throttle_parameters(self) -> ThrottleParameters:
        """The login throttle's four settings, keyed by ``AttemptThrottle`` keyword."""
        return {
            "initial_delay": self.throttle_initial_delay,
            "multiplier": self.throttle_multiplier,
            "max_delay": self.throttle_max_delay,
            "forget_after": self.throttle_forget_after,
        }

    def missing_requirements(self) -> tuple[str, ...]:
        """Names of the settings that must be present before auth can be served.

        Deliberately *not* a per-user check: a roster user with no password
        hash, or with no mapped OIDC subject, is denied individually by the
        verify/callback routes. Only deployment-wide gaps — the ones that would
        make every answer meaningless — belong here, since anything named here
        takes the whole sidecar down to 503.

        The two OIDC client credentials are reported under their *resolved*
        variable names (:attr:`oidc_client_id_var`), not the defaults: a
        deployment that pointed the config at ``FACILITY_IDP_CLIENT`` must be
        told to set ``FACILITY_IDP_CLIENT``, or the message sends an operator to
        set a variable nothing reads.

        The two session-codec preconditions — a non-blank signing secret and a
        positive lifetime — are checked here rather than trusted from
        :meth:`from_env`'s normalization. ``configured`` is what
        :func:`create_app` consults before building the
        :class:`~osprey.services.auth_sidecar.sessions.SessionCodec`, and that
        codec raises on either. Checking the values themselves makes
        "servable implies constructible" true of any :class:`AuthSettings`,
        however it was built, instead of true only of ones that came through
        the parser — otherwise a directly-constructed
        ``AuthSettings(method="password", session_secret="   ")`` reports
        servable and then kills the factory, taking the healthcheck that would
        have explained it down too. The login throttle's four parameters are
        held to the same rule: each one
        :func:`~osprey.services.auth_sidecar.throttle.throttle_problems` names
        is reported under its variable, because the factory builds the throttle
        from them.

        Returns:
            Env-var names (never values), sorted for a stable log line. Empty
            when the sidecar can serve.
        """
        missing: set[str] = set()
        if self.method not in SUPPORTED_METHODS:
            missing.add(ENV_METHOD)
        if not self.session_secret.strip():
            missing.add(ENV_SESSION_SECRET)
        if self.session_lifetime <= 0:
            missing.add(ENV_SESSION_LIFETIME)
        missing.update(
            _THROTTLE_ENV[name] for name in throttle_problems(**self.throttle_parameters)
        )
        if self.method == METHOD_OIDC:
            if not self.state_secret.strip():
                missing.add(ENV_STATE_SECRET)
            if not self.oidc_issuer:
                missing.add(ENV_OIDC_ISSUER)
            if not self.external_origin:
                missing.add(ENV_EXTERNAL_ORIGIN)
            if not self.oidc_client_id:
                missing.add(self.oidc_client_id_var)
            if not self.oidc_client_secret:
                missing.add(self.oidc_client_secret_var)
            # A scope list without `openid` is not a narrower login, it is a
            # different protocol: the IdP issues no ID token, so the nonce and
            # audience checks this module rests on have nothing to check. It is
            # reported here — rather than silently re-added — so the operator
            # who removed it is told, and every login stays refused until they
            # put it back.
            if REQUIRED_OIDC_SCOPE not in self.oidc_scopes:
                missing.add(ENV_OIDC_SCOPES)
        return tuple(sorted(missing))

    def roster_collisions(self) -> dict[str, list[str]]:
        """Roster usernames that key the same per-user env vars.

        ``alice-b`` and ``alice_b`` both map to the suffix ``ALICE_B``, so they
        would share one ``OSPREY_AUTH_PW_HASH_ALICE_B`` entry — one operator's
        password opening another's terminal, which is precisely the isolation
        this service exists to establish. There is no safe way to serve such a
        roster, so a collision refuses the whole sidecar rather than guessing
        which user the credential belongs to.

        Returns:
            ``{suffix: [colliding usernames]}``, empty when the roster is
            unambiguous. Detection is
            :func:`~osprey.services.auth_sidecar.roster_env.env_var_suffix_collisions`,
            shared with lint and credential provisioning.
        """
        return env_var_suffix_collisions(self.users)

    @property
    def configured(self) -> bool:
        """Whether the sidecar can serve anything beyond ``/health``."""
        return not self.missing_requirements() and not self.roster_collisions()

    def password_hash(self, user: str) -> str | None:
        """The stored hash for ``user``, or ``None`` if the roster has none."""
        return self.password_hashes.get(user)

    def oidc_subject(self, user: str) -> str | None:
        """The IdP identity mapped to ``user``, or ``None`` if unmapped."""
        return self.oidc_subjects.get(user)

    def access(self, user: str) -> frozenset[str]:
        """The principals admitted to ``user``'s terminal.

        :data:`OWNER_ONLY` for a user not on the roster and for one carrying no
        access rule — the two cases that mean "this card opens for its own user
        and nobody else". An empty set for a roster user whose rule could not be
        read; :data:`NOBODY` says why that is not owner-only.

        Args:
            user: Roster username.

        Returns:
            The admitted principals, as the render spelled them.
        """
        return self.roster_access.get(user, OWNER_ONLY)

    def label(self, card: str) -> str:
        """The title a chooser shows for ``card``.

        The app's ``name:`` for a shared app card; the roster name for every
        other card, and for a name off the roster.

        Args:
            card: Roster card name.

        Returns:
            The card's title.
        """
        return self.roster_labels.get(card, card)

    def shared(self, user: str) -> bool:
        """Whether ``user``'s terminal is open to anybody but its own user.

        True exactly when :meth:`access` is not :data:`OWNER_ONLY` — for a
        card admitting the whole roster (the ``any`` shorthand), for one naming
        particular identities or domains, and for one whose rule is unreadable,
        which admits nobody but is still not a private card. ``False`` for a
        user not on the roster.
        """
        return self.access(user) != OWNER_ONLY

    def subject_matches(self, identity: str) -> tuple[tuple[str, str], ...]:
        """Every roster entry whose mapped IdP identity ``identity`` matches.

        The service's one reverse match — the deliberate exception to the rule
        that a login only ever consults the clicked card's own mapping. It
        exists because a shared card is opened by *somebody else's* identity,
        and nothing but the roster says whose.

        Every entry is compared, each in constant time through
        :func:`~osprey.services.auth_sidecar.identity_headers.same_identity`,
        with no early break. Stopping at the first hit would let the comparison
        count say which entry matched and how early it sits in the roster, and
        an identity two entries share has to surface as ambiguity rather than be
        resolved by declaration order — so every match is returned and the
        caller decides what more than one means.

        Args:
            identity: The value the identity provider asserted for
                :attr:`oidc_claim`.

        Returns:
            ``(username, mapped identity)`` pairs, in roster-mapping order.
            Empty when the identity is mapped to no entry.
        """
        return tuple(
            (name, configured)
            for name, configured in self.oidc_subjects.items()
            if same_identity(identity, configured, claim=self.oidc_claim)
        )

    def owner_admitted(self, card: str) -> bool:
        """Whether ``card``'s own user is still admitted by their own credential.

        The one predicate the three own-user paths share — the password login,
        ``/verify``'s own-shape session, and the OIDC callback's own arm — so
        the owner's standing is spelled once rather than re-derived three ways.

        ``self`` is a member like any other, and that is what makes it
        meaningful beside the others: ``[self, domain:x]`` shares the card with
        a domain *and* keeps the owner's own login working, while
        ``[domain:x]`` alone hands the card over and locks its own user out —
        a distinction an operator can only express if ``self`` is read here.
        An owner-only card carries ``self`` and answers ``True`` trivially, and
        a set that could not be read carries nothing and answers ``False``.

        The owner is also admitted as an ordinary roster member whenever the
        set carries ``roster``; that path is :meth:`card_admits`, which needs an
        asserted identity. This one deliberately does not — it is asked before
        an identity exists, and about the credential the card itself minted.

        Args:
            card: The roster entry whose own user is logging in.

        Returns:
            ``True`` when ``self`` is among the card's principals. A name that
            is not on the roster answers ``True`` as well, because
            :meth:`access` reads an unknown card as owner-only; every caller
            refuses an unknown card before reaching here, so the question is
            never actually asked of one.
        """
        return ACCESS_SELF in self.access(card)

    def _principal_covers(self, member: str, identity: str) -> bool:
        """Whether one principal covers ``identity``. See :meth:`card_admits`."""
        if member == ACCESS_ROSTER:
            return bool(self.subject_matches(identity))
        if member.startswith(ACCESS_USER_PREFIX):
            return same_identity(identity, member[len(ACCESS_USER_PREFIX) :], claim=self.oidc_claim)
        if member.startswith(ACCESS_DOMAIN_PREFIX):
            return same_domain(identity, member[len(ACCESS_DOMAIN_PREFIX) :])
        # ``self`` — and any member a future render learns to emit that this
        # sidecar does not know yet. Neither admits: the owner's own login is
        # the ordinary non-shared path rather than a rule, and an unrecognised
        # principal must not be guessed at.
        return False

    def card_admits(self, card: str, identity: str) -> bool:
        """Whether ``card``'s access rule admits somebody asserting ``identity``.

        The predicate behind a shared card, asked at login and again at every
        ``/verify`` subrequest — the second is why it takes only stored values
        and never a token: nothing about the handshake survives to be re-asked.

        Each principal kind answers for itself: ``roster`` admits an identity
        mapped to any roster entry (:meth:`subject_matches`), ``user:<id>``
        admits that one identity, and ``domain:<d>`` admits any identity in that
        domain. ``self`` admits nobody here — the card's own user reaches it by
        logging in as themselves, which is not an admission rule — so an
        owner-only card and one with no readable rule both answer ``False``,
        as does a card that is not on the roster.

        **Every member is evaluated, with no early break**, and the results are
        combined at the end: the members are unioned (a set of allows, never a
        deny), and short-circuiting on the first hit would leak through timing
        which principal did the admitting. Members are compared in the sorted
        order the render emitted them in, so the work does not depend on set
        iteration order either.

        Args:
            card: The roster entry whose terminal is being opened.
            identity: The identity asserted for :attr:`oidc_claim` — at login by
                the validated ID token, on re-validation by the session.

        Returns:
            ``True`` only when at least one principal covers ``identity``.
        """
        covering = [
            self._principal_covers(member, identity) for member in sorted(self.access(card))
        ]
        return any(covering)

    def knows_user(self, user: str) -> bool:
        """Whether ``user`` is on this deployment's roster."""
        return user in self.users

    def user_history_all(self, user: str) -> bool:
        """Whether ``user``'s own roster entry says ``history: all``."""
        return user in self.history_all_users

    def role_history_all(self, role: str) -> bool:
        """Whether the role named ``role`` says ``history: all``.

        ``""`` — no role — never does.
        """
        return bool(role) and env_var_suffix(role) in self.history_all_roles

    def knows_reader(self, name: str) -> bool:
        """Whether ``name`` is a configured agent-record reader now."""
        return name in self.readers

    def reader_subject(self, name: str) -> str | None:
        """The IdP identity reader ``name`` signs in as, or ``None`` for none."""
        return self.reader_subjects.get(name)


def get_settings(request: Request) -> AuthSettings:
    """The running app's settings — usable directly or as a FastAPI dependency."""
    settings: AuthSettings = request.app.state.settings
    return settings


def _require_wired(request: Request, attribute: str, description: str) -> Any:
    """Fetch a shared object built by :func:`create_app`, or fail loudly.

    The single implementation behind every shared-object accessor below, so the
    three cannot drift into three different behaviors for the same condition.

    Raises:
        RuntimeError: If the object was never built, which happens only when the
            settings are unservable. Route code never sees this — the
            configuration guard has already refused the request with 503 — so it
            is an assertion about wiring, not a case for callers to handle.
    """
    value = getattr(request.app.state, attribute, None)
    if value is None:
        raise RuntimeError(
            f"auth sidecar has no {description}; the configuration guard should have "
            "refused this request"
        )
    return value


def get_session_codec(request: Request) -> SessionCodec:
    """The app's one session codec — usable directly or as a FastAPI dependency.

    Every route that touches a session cookie goes through this rather than
    constructing its own: one signing secret, one maximum age, and above all one
    clock, so an expiry stamped by the login route is checked against the same
    time source by verify.

    Raises:
        RuntimeError: See :func:`_require_wired`.
    """
    codec: SessionCodec = _require_wired(request, "session_codec", "session codec")
    return codec


def get_revocation_store(request: Request) -> RevocationStore:
    """The app's one revocation store — usable directly or as a dependency.

    Logout writes to it and verify reads it, so they must be the same object:
    two stores would mean a logout that revokes a session nothing checks. The
    store keeps its own ``time.time`` clock, matching the absolute epoch
    expiries carried in session cookies — deliberately not the codec's clock,
    which tests may have moved.

    Raises:
        RuntimeError: See :func:`_require_wired`.
    """
    store: RevocationStore = _require_wired(request, "revocation_store", "revocation store")
    return store


def get_attempt_throttle(request: Request) -> AttemptThrottle:
    """The app's one login-attempt throttle — usable directly or as a dependency.

    A throttle is only a throttle if every attempt lands in the same one; a
    per-route or per-request instance would count each attempt as the first and
    never close a window. It runs on ``time.monotonic`` by design (see
    :mod:`~osprey.services.auth_sidecar.throttle`), so a wall-clock step cannot
    open a window early — another reason it does not share the codec's clock.

    Raises:
        RuntimeError: See :func:`_require_wired`.
    """
    throttle: AttemptThrottle = _require_wired(request, "attempt_throttle", "attempt throttle")
    return throttle


def get_audit_throttle(request: Request) -> AttemptThrottle:
    """The app's one *ledger* window — deliberately not the login throttle.

    A refusal an unauthenticated caller can reach for free would otherwise
    append one audit record per request, so the ones that can be are filed
    through a window: the first refusal in each window is recorded and the rest
    are folded into it (see
    :func:`~osprey.services.auth_sidecar.routes.oidc._refuse_login`).

    That is a *second, separate* :class:`~osprey.services.auth_sidecar.throttle.AttemptThrottle`
    instance and not the login one, because the two are governed by opposite
    rules. The login throttle grows only on attempts that were actually
    evaluated — growing it on unevaluated ones is the ratchet
    :mod:`~osprey.services.auth_sidecar.throttle` exists to make impossible,
    since it would let anyone spamming a roster name delay that operator's real
    login. The ledger window, by contrast, is grown by exactly those unevaluated
    refusals, because bounding how often the file repeats itself is its whole
    job. One object cannot obey both rules, so there are two: a window that
    delays a login and a window that de-duplicates a record can never be
    confused for one another.

    Same class and same parameters, on purpose — the append rate an operator
    reasons about is then the familiar one — but never the same instance.

    Raises:
        RuntimeError: See :func:`_require_wired`.
    """
    throttle: AttemptThrottle = _require_wired(request, "audit_throttle", "audit throttle")
    return throttle


WEBSOCKET_REFUSAL_CODE = 1011
"""Close code for a websocket refused by the guard (RFC 6455 "internal error").

The honest code for "this gate cannot decide right now" — the same thing the
503 says on the HTTP side. 1008 (policy violation) would claim the request was
evaluated and rejected, which is not what happened.

What a real client sees is not this number: a close sent before the handshake
is accepted is turned by uvicorn into an HTTP 403 rejection of the upgrade, so
the socket never opens at all. The code is what the ASGI test client observes,
and the reason it is pinned in tests — treat it as the refusal's identity
in-process, not as a promise about the wire.
"""


class ConfigurationGuard:
    """Pure-ASGI middleware refusing every path but ``/health`` when unconfigured.

    Placed outside the routes on purpose. The alternative — a dependency each
    route declares — fails open the first time someone adds a route and forgets
    it, and "someone forgets" is not an acceptable failure mode for the only
    thing standing between a browser and another operator's terminal.

    **Pure ASGI, not** :class:`~starlette.middleware.base.BaseHTTPMiddleware`.
    That base class only dispatches ``http`` scopes and passes everything else
    straight through, so a websocket route on an unconfigured sidecar would
    complete its handshake and start exchanging frames past a gate that believes
    it is refusing all traffic. The sidecar serves no websocket route today,
    which is exactly why this must be structural: the failure would arrive with
    whoever adds the first one, long after this reasoning is out of view.

    Refusals are shaped per protocol:

    * ``http`` → 503 with a JSON body. nginx turns any non-2xx subrequest answer
      into a denial, and 503 says "this gate is not operational" rather than
      implying credentials were evaluated and rejected.
    * ``websocket`` → closed with :data:`WEBSOCKET_REFUSAL_CODE`, without ever
      accepting the handshake.
    * anything else (``lifespan``) → passed through untouched. Startup and
      shutdown must run whatever the configuration, or an unconfigured app
      could not even boot to serve its healthcheck.
    """

    def __init__(self, app: ASGIApp, settings: AuthSettings) -> None:
        """Wrap ``app``, refusing traffic while ``settings`` are unservable.

        Args:
            app: The next ASGI application in the stack.
            settings: The app's settings. Servability is evaluated once, here:
                the settings are frozen and read at process start, and this
                check sits in front of every request, so re-deriving it per
                request would re-scan the roster for collisions on the hot path
                to reach an answer that cannot have changed.
        """
        self.app = app
        self.settings = settings
        self._servable = settings.configured

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        """Refuse, or hand the scope on."""
        if (
            self._servable
            or scope["type"] not in ("http", "websocket")
            or scope.get("path") == HEALTH_PATH
        ):
            await self.app(scope, receive, send)
            return

        if scope["type"] == "websocket":
            await send({"type": "websocket.close", "code": WEBSOCKET_REFUSAL_CODE})
            return

        response = JSONResponse(
            status_code=503,
            content={
                "detail": (
                    "auth sidecar is not configured; refusing all authentication "
                    "(see the service log for the missing settings)"
                )
            },
        )
        await response(scope, receive, send)


def _include_available_routers(app: FastAPI) -> None:
    """Include each route module in :data:`_ROUTE_MODULES` that exists.

    The extension point for the verify/login/logout/oidc tasks: land
    ``routes/<name>.py`` exposing a ``router``, and this factory picks it up
    with no edit here. A module that has not landed is skipped; an ImportError
    from *within* a module that has landed propagates, so a route broken by a
    bad import fails loudly at startup instead of quietly not existing.
    """
    for name in _ROUTE_MODULES:
        module_path = f"{_ROUTES_PACKAGE}.{name}"
        try:
            module = import_module(module_path)
        except ModuleNotFoundError as exc:
            if exc.name not in (module_path, _ROUTES_PACKAGE):
                raise
            continue
        app.include_router(module.router)


def create_app(env: Mapping[str, str] | None = None) -> FastAPI:
    """Create the auth sidecar's FastAPI application.

    Args:
        env: Environment mapping to configure from. Defaults to the process
            environment; tests pass an explicit mapping.

    Returns:
        A configured app, constructible whatever the environment holds. When a
        required setting is missing it still starts and still answers
        ``/health`` — every other path is refused with 503.
    """
    settings = AuthSettings.from_env(env)

    app = FastAPI(
        title="OSPREY Auth Sidecar",
        description="Authenticates multi-user web-terminal access at the nginx perimeter",
        version="1.0.0",
        # Deliberately unlike the sibling interface factories: a security
        # perimeter publishes no schema of its own routes. `app.openapi()` still
        # builds one in-process for tests; only the served endpoints are gone.
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
    )
    app.state.settings = settings
    # Evaluated once: the settings are frozen, so the answer cannot change, and
    # the healthcheck is polled continuously — no reason to re-scan the roster
    # for collisions on every poll.
    servable = settings.configured
    # Built once, here, and shared by every route through `get_session_codec`.
    # Only when the settings are servable: `SessionCodec` refuses an empty
    # secret (correctly — an unsigned cookie is a forgeable one), and the app
    # has to start regardless so the healthcheck can report why it will not
    # serve. `configured` implies a non-empty session secret, so this
    # construction cannot raise.
    app.state.session_codec = (
        SessionCodec(settings.session_secret, max_age=settings.session_lifetime)
        if servable
        else None
    )
    # The other two shared stores, same pattern and same reason. Each is
    # per-process state that only means anything if every route touches the one
    # instance: a second revocation store is a logout nothing checks, a second
    # throttle counts every attempt as the first. Both keep their own clocks
    # (`time.time` for the store, to match the absolute expiries in session
    # cookies; `time.monotonic` for the throttle, so a clock step cannot open a
    # window early) — deliberately not the codec's. The revocation store is the
    # one of these that also keeps a copy on disk, in the state directory, so a
    # logout survives a restart; the in-process instance is still the
    # authoritative one. The directory comes from this factory's `env`, so a
    # test that configures the app with an explicit mapping never picks up a
    # variable from the real process environment.
    revocation_directory = state_directory(env) if servable else None
    app.state.revocation_store = RevocationStore(revocation_directory) if servable else None
    if servable and revocation_directory is None:
        logger.warning(
            "logouts are held in memory only: %s names no absolute directory, so a restart "
            "of this service forgets them",
            STATE_DIR_ENV,
        )
    app.state.attempt_throttle = (
        AttemptThrottle(**settings.throttle_parameters) if servable else None
    )
    # A THIRD window, and never the login one: this is the bound on how often
    # the audit ledger repeats itself, grown by refusals that were never
    # evaluated. `throttle.py` forbids growing the login window that way — it
    # would let an unauthenticated caller delay a named operator's real login —
    # so the two uses get their own instances. It keeps the fixed default shape
    # on purpose: the deployment's throttle settings describe how logins are
    # slowed, and this window bounds how often the ledger repeats a refusal.
    app.state.audit_throttle = AttemptThrottle() if servable else None

    @app.get(HEALTH_PATH)
    async def health() -> dict[str, Any]:
        """Liveness probe. Answers 200 even unconfigured, and names no secret."""
        return {
            "status": "ok",
            "service": SERVICE_NAME,
            "method": settings.method,
            "configured": servable,
        }

    _include_available_routers(app)

    # Installed only against a real minted secret. There is no ephemeral
    # fallback key: one would let a session-touching route quietly issue state
    # cookies signed by a secret that dies with the process and that no other
    # replica or restart can verify — the failure would surface as unexplainable
    # intermittent OIDC handshake errors. Without the secret the middleware is
    # simply absent, so touching `request.session` raises at the call site and
    # names the real problem.
    if settings.state_secret:
        app.add_middleware(
            SessionMiddleware,
            secret_key=settings.state_secret,
            session_cookie=STATE_COOKIE_NAME,
            path=STATE_COOKIE_PATH,
            max_age=STATE_COOKIE_MAX_AGE,
            same_site=STATE_COOKIE_SAME_SITE,
            https_only=settings.tls_enabled,
        )
    # Added last, so it is the outermost layer: a refused request reaches
    # neither the session middleware nor any route.
    app.add_middleware(ConfigurationGuard, settings=settings)

    _log_configuration(settings, env)

    return app


def _log_configuration(settings: AuthSettings, env: Mapping[str, str] | None) -> None:
    """Emit the startup breadcrumbs an operator needs to diagnose a lockout.

    Every message names variables, never values. Called once from
    :func:`create_app`, after the app is assembled.
    """
    missing = settings.missing_requirements()
    collisions = settings.roster_collisions()

    if missing:
        logger.error(
            "auth sidecar is not configured and will refuse every request except %s: "
            "unset or invalid %s",
            HEALTH_PATH,
            ", ".join(missing),
        )
    if collisions:
        # Named in full: the operator has to rename one of the users, and the
        # suffix alone would not tell them which two names collided.
        logger.error(
            "auth sidecar refuses to serve an ambiguous roster: %s. Two usernames that "
            "map to one env-var suffix would share a single credential; rename one.",
            "; ".join(
                f"{', '.join(names)} all key {PW_HASH_VAR_PREFIX}{suffix}"
                for suffix, names in sorted(collisions.items())
            ),
        )
    if settings.configured and not settings.users:
        logger.warning(
            "auth sidecar started with an empty roster (%s is unset or blank): no user "
            "can be authenticated, so every terminal stays locked",
            ENV_USERS,
        )
    if settings.method == METHOD_PASSWORD:
        # A warning, never a requirement: every other roster user is still served.
        problems = [
            (user, problem)
            for user, stored in settings.password_hashes.items()
            if (problem := stored_hash_problem(stored)) is not None
        ]
        if problems:
            logger.warning(
                "stored password hash cannot be evaluated for %s: no password will log them "
                "in until it is replaced with `osprey users passwd <user>`",
                "; ".join(
                    f"{user} ({PW_HASH_VAR_PREFIX}{env_var_suffix(user)}: {problem})"
                    for user, problem in problems
                ),
            )

    source: Mapping[str, str] = os.environ if env is None else env
    if _is_unrecognized_flag(source.get(ENV_TLS_ENABLED)):
        logger.warning(
            "%s is set to a value that is neither true nor false; reading it as false, "
            "so cookies will be issued without the Secure attribute",
            ENV_TLS_ENABLED,
        )
    for name, var in _THROTTLE_ENV.items():
        raw = source.get(var)
        if raw is not None and raw.strip() and math.isnan(_throttle_number(raw, math.nan)):
            logger.warning(
                "%s is set to %s, which is not a finite number; the login throttle uses "
                "the default %s instead",
                var,
                _logged_value(raw),
                THROTTLE_DEFAULTS[name],
            )

    origin_is_https = settings.external_origin.startswith("https://")
    if settings.external_origin and origin_is_https != settings.tls_enabled:
        # Both directions are real failures, and they fail differently enough
        # that one shared message would misdiagnose whichever one it did not
        # describe.
        if origin_is_https:
            # The browser reaches this deployment over HTTPS, but every cookie
            # the sidecar issues will lack Secure, so any incidental plain-HTTP
            # request to the same host leaks them.
            logger.warning(
                "%s is an https origin but %s is false: cookies will be issued without "
                "the Secure attribute on a TLS deployment — one of the two settings is wrong",
                ENV_EXTERNAL_ORIGIN,
                ENV_TLS_ENABLED,
            )
        else:
            # Worse than a leak: a browser silently discards a Secure cookie
            # sent over http, so every login appears to succeed and nothing is
            # ever unlocked. Nothing in the response says why.
            logger.warning(
                "%s is a cleartext origin but %s is true: browsers discard Secure cookies "
                "on http, so logins will appear to succeed and unlock nothing — one of the "
                "two settings is wrong",
                ENV_EXTERNAL_ORIGIN,
                ENV_TLS_ENABLED,
            )
    elif not settings.tls_enabled:
        logger.warning(
            "auth sidecar is serving on a cleartext origin: session cookies will be "
            "issued without the Secure attribute"
        )
