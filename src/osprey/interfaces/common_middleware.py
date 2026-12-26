"""Shared middleware for OSPREY FastAPI applications.

Two of the four classes here are about presentation — caching headers and
turning an unhandled exception into structured JSON. The other two are the
HTTP surface's safety layers, one at each end of the stack:

* :class:`WebAuthMiddleware` is the gate, installed outermost. It is what
  stands between a browser (or a process the agent spawned inside its own
  sandbox) and every OSPREY interface's HTTP and websocket surface, and it
  files every ``401``/``403`` it answers in the unified audit ledger.
* :class:`HttpAuditMiddleware` is installed innermost, and files every
  *admitted* state-changing request. Together they make the ledger able to
  answer both halves of the operator's question: what was turned away, and
  what got through.

Neither emitter can cost the request it describes — see
:func:`_emit_audit_record`.

**The two halves are not symmetric about websockets, deliberately.** A
*refused* handshake is filed by the gate on the ``web_auth`` surface (with
method :data:`WEBSOCKET_METHOD`, which a websocket does not otherwise have).
An *admitted* upgrade is not filed here at all: :class:`HttpAuditMiddleware`
only wraps ``http`` scopes, because :data:`SAFE_METHODS` is an HTTP notion and
a socket has no method to discriminate on. What flows through an accepted
socket — terminal input, chat turns — is audited where it is understood, by
the spawn and posture emitters in
:mod:`osprey.interfaces.web_terminal.routes.websocket`, never on
``http_mutation``. So: refused upgrades on ``web_auth``, admitted ones on the
spawn/posture surfaces, and nothing websocket-shaped in between.
"""

import hashlib
import html
import json
import logging
import os
import re
from collections.abc import Callable, Iterable, Mapping
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, NamedTuple
from urllib.parse import parse_qs, parse_qsl, urlencode

from starlette.exceptions import HTTPException
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import ClientDisconnect, Request
from starlette.responses import JSONResponse, Response
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from osprey.audit.envelope import DECISION_ALLOWED, DECISION_REFUSED, POSTURE_SOURCE_APP
from osprey.docs_links import PERIMETER_LIMITS_URL
from osprey.interfaces._assets import CACHE_IMMUTABLE, CACHE_REVALIDATE
from osprey.interfaces.web_auth import (
    JudgeAdmission,
    JudgeGrants,
    Tier,
    WebCredentials,
    classify,
    get_web_credentials,
    judge_admission,
    judge_grants_of,
    panel_registry_of,
)
from osprey.utils.owner_header import OWNER_HEADER

if TYPE_CHECKING:  # pragma: no cover - typing only
    from osprey.audit.dedup import RecordedDecision

logger = logging.getLogger("osprey.interfaces.middleware")

__all__ = [
    "APP_PANEL_VENDOR_MOUNT",
    "ASSET_CORS_HEADERS",
    "AUDITED_REFUSAL_STATUSES",
    "AUDIT_ACCOUNT_HEADER",
    "AUDIT_ACCOUNT_KEY",
    "AUDIT_EXPECTED_ACCOUNT_KEY",
    "AUDIT_OIDC_SUBJECT_KEY",
    "AUDIT_ROLE_HEADER",
    "AUDIT_ROLE_SOURCE_HEADER",
    "AUDIT_SUBJECT_HEADER",
    "EXEMPT_PATHS",
    "EXTERNAL_ORIGIN_ENV",
    "FACILITY_TIMEZONE_ATTRIBUTE",
    "FIRST_PARTY_PANEL_STATIC",
    "FIRST_PARTY_PANEL_VIEWERS",
    "FORM_BODY_ROUTES",
    "FORM_BODY_TYPES",
    "FORM_UPLOAD_HEADER",
    "HTTP_MUTATION_POSTURE",
    "HTTP_MUTATION_SURFACE",
    "MAX_BODY_PEEK_BYTES",
    "MAX_FORWARDED_VALUE_CHARS",
    "MAX_SESSION_COOKIE_CANDIDATES",
    "MOUNT_SEGMENT_RE",
    "OPERATOR_SECRET_HEADER",
    "OWNER_STATE_KEY",
    "PANEL_ADMISSION_STATE_KEY",
    "PANEL_ASSET_SUBPATHS",
    "PANEL_CAP_ROOTS",
    "PANEL_CAP_SEGMENT",
    "REASON_MUTATION",
    "REASON_MUTATION_UNANSWERED",
    "REASON_ROUTE_REFUSED",
    "REFUSAL_REASONS",
    "SAFE_METHODS",
    "SESSION_COOKIE_BASE",
    "STATIC_MOUNT_PREFIXES",
    "STORAGE_SCOPE_ATTRIBUTE",
    "TERMINAL_USER_ENV",
    "TOKEN_EXCHANGE_PATHS",
    "UNSAFE_FORWARDED_VALUE",
    "URL_MOUNT_ROOT",
    "URL_PREFIX_ENV",
    "WEBSOCKET_REFUSAL_CODE",
    "WEB_AUTH_POSTURE",
    "WEB_AUTH_SURFACE",
    "WEB_PORT_ENV",
    "ExceptionLoggingMiddleware",
    "ForwardedIdentity",
    "HttpAuditMiddleware",
    "NoCacheStaticMiddleware",
    "WebAuthMiddleware",
    "admin_owner",
    "apply_url_prefix",
    "compute_url_prefix",
    "explicit_url_prefix",
    "forwarded_identity",
    "is_exempt_path",
    "is_panel_asset_path",
    "is_panel_cap_path",
    "read_cookie_candidates",
    "read_cookies",
    "resolve_storage_scope",
    "session_cookie_name",
    "session_cookie_path",
    "url_mount_prefix",
]


#: Where an application panel's backend serves its panel directory's
#: ``vendor/`` (``apps/<name>/panel/vendor/``): the panel is served at the
#: backend's root, so its vendor files sit under this mount.
APP_PANEL_VENDOR_MOUNT = "/vendor/"

_IMMUTABLE = CACHE_IMMUTABLE
_UNCACHED = "no-cache, no-store, must-revalidate"


def _is_served_vendor_path(path: str) -> bool:
    """Whether ``path`` is a vendor file this process serves itself.

    True for OSPREY's own ``/static/…/vendor/`` trees and an application
    panel's :data:`APP_PANEL_VENDOR_MOUNT`. Never for proxied panel traffic
    (``/panel/<id>/…``, whose headers are its upstream's) or a cap path.
    """
    if is_panel_cap_path(path):
        return False
    if path.startswith("/static/"):
        return "/vendor/" in path
    return path.startswith(APP_PANEL_VENDOR_MOUNT)


class NoCacheStaticMiddleware(BaseHTTPMiddleware):
    """Control browser caching for static assets and API responses.

    Vendor files (versioned paths like plotly-3.3.1.min.js or
    pdfjs-6.5.438/wasm/jbig2.wasm) are cached aggressively — they never change
    without a path bump. That holds only for
    the vendor files this process serves (:func:`_is_served_vendor_path`), only
    for a ``GET``/``HEAD`` answered 200, and never over a route's own
    ``no-store``: an error or redirect on a vendor path is uncached, so it
    cannot outlive the deploy that produced it. Proxied panel traffic keeps its
    upstream's headers. API paths are uncached.

    A first-party file under ``/static/`` or ``/design-system/`` is never served
    stale, and never by leaving the browser to guess. The asset mounts answer a
    plain URL ``no-cache`` (stored, revalidated by content on every use) and a
    fingerprinted one ``immutable`` (:mod:`osprey.interfaces._assets`); this
    layer keeps exactly those two answers and marks everything else under those
    paths uncached. A page's scripts import names from the design system's
    modules, so a copy from the previous deploy stops the page at load; both
    answers rule that out.
    """

    async def dispatch(self, request: Request, call_next):
        response = await call_next(request)
        path = request.url.path
        if _is_served_vendor_path(path):
            if "no-store" in response.headers.get("Cache-Control", "").lower():
                pass
            elif request.method in ("GET", "HEAD") and response.status_code == 200:
                response.headers["Cache-Control"] = _IMMUTABLE
            else:
                response.headers["Cache-Control"] = _UNCACHED
        elif path.startswith(("/static/", "/design-system/")):
            # The asset mounts state their own policy on an answer that carries
            # a file (osprey.interfaces._assets); anything else under these
            # paths, an error or a rendered page, is uncached.
            if response.headers.get("Cache-Control") not in (CACHE_IMMUTABLE, CACHE_REVALIDATE):
                response.headers["Cache-Control"] = _UNCACHED
        elif path.startswith("/api/"):
            response.headers["Cache-Control"] = _UNCACHED
        return response


#: The status a request is closed with when its client has already gone
#: (nginx's "client closed request"); the standard registry has no code for it.
_CLIENT_CLOSED_REQUEST = 499


class ExceptionLoggingMiddleware(BaseHTTPMiddleware):
    """Catch unhandled exceptions — log traceback + return structured JSON 500.

    A client that abandons its request is not a server error: it costs one
    DEBUG line with no traceback and is answered ``499``, which nobody reads.
    """

    async def dispatch(self, request: Request, call_next):
        try:
            return await call_next(request)
        except ClientDisconnect:
            logger.debug("Client disconnected on %s %s", request.method, request.url.path)
            return Response(status_code=_CLIENT_CLOSED_REQUEST)
        except Exception as exc:
            logger.error(
                "Unhandled exception on %s %s", request.method, request.url.path, exc_info=True
            )
            return JSONResponse(
                status_code=500,
                content={"error": str(exc), "path": request.url.path},
            )


#: The header a non-browser operator client carries the operator secret in. In
#: the multi-user shape nginx forwards the deployment's value under this name;
#: in the single-user shape it is what a script or a probe uses instead of a
#: cookie. Lower-cased, because ASGI header names arrive lower-cased.
OPERATOR_SECRET_HEADER = "x-osprey-terminal-secret"  # noqa: S105 -- names a header, holds no secret

#: The stem of the browser session cookie's name. The settled port is appended
#: (see :func:`session_cookie_name`) so two OSPREY servers on the same host —
#: which share an origin as far as a cookie is concerned, since cookies ignore
#: ports — do not overwrite each other's session.
SESSION_COOKIE_BASE = "osprey_terminal_session"

#: Where the settled port is published for :func:`session_cookie_name`. Read,
#: never popped: it is not a credential and the cookie-exchange route and this
#: middleware must derive the same name from it.
WEB_PORT_ENV = "OSPREY_WEB_PORT"

#: The origin browsers actually reach this app at, when something in front of
#: the app rewrites it. Set by an nginx deployment, where the app's own ``Host``
#: header is the internal service name and would never match the ``Origin`` a
#: browser sends. Unset in the single-user shape, where the two agree.
EXTERNAL_ORIGIN_ENV = "OSPREY_TERMINAL_EXTERNAL_ORIGIN"

#: The multi-user deployment's per-container user name, which is also the URL
#: path prefix nginx mounts that container at. Read, never popped: it is not a
#: credential, and every layer that builds a browser-facing URL must derive the
#: same prefix from it.
TERMINAL_USER_ENV = "OSPREY_TERMINAL_USER"

#: The browser-facing URL prefix this app is served under, stated in full, for
#: a front door that is not the multi-user nginx one — JupyterHub's
#: ``jupyter-server-proxy``, which serves a port at
#: ``<JUPYTERHUB_SERVICE_PREFIX>proxy/<port>/`` (or a named entry at
#: ``<JUPYTERHUB_SERVICE_PREFIX><name>/``) and strips that prefix before it
#: proxies, exactly as nginx strips ``/u/<user>``. Wins over the prefix
#: :data:`TERMINAL_USER_ENV` derives when both are set. Read, never popped, for
#: the reason that one is: it is not a credential, and every layer that builds a
#: browser-facing URL must derive the same prefix. See :func:`compute_url_prefix`.
URL_PREFIX_ENV = "OSPREY_TERMINAL_URL_PREFIX"

#: The names a mount segment may be spelled with.
#:
#: :func:`compute_url_prefix` splices the name into URL paths *and* into header
#: values — ``x-forwarded-prefix`` on every proxied panel hop, the token
#: exchange's ``Location`` — and escapes it for neither, so the name has to
#: stand for itself in both: ASCII, and nothing a path would have to
#: percent-encode. nginx admits the same characters in front of the same mount,
#: so a name outside them has no front door to arrive through either.
#:
#: The first character must be alphanumeric, which is what keeps ``.`` and
#: ``..`` from naming a mount. nginx's own class is applied to a URI it has
#: already normalised; a mount name is normalised by nobody, and ``/u/..`` is a
#: prefix that climbs out of the mount it claims to name wherever it is
#: resolved. :func:`is_exempt_path` refuses a dot-segment on the same grounds.
#:
#: Not the same question as
#: :data:`~osprey.deployment.web_terminals.roster.USERNAME_CHARSET_RE`, which
#: is stricter and gates the roster at render time — that one asks which names a
#: deployment can keep apart (one audit directory each, one nginx location
#: each), this one asks which names this process can spell. A rendered
#: deployment clears both; a hand-set variable is what this one is here for.
MOUNT_SEGMENT_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")

#: The URL path every per-user container is mounted under: user ``alice``'s
#: container is served at ``<URL_MOUNT_ROOT>/alice/``.
#:
#: This is the one spelling of the root. nginx's locations and its return-to
#: allowlist, the landing cards, the login URLs, the auth sidecar's default
#: return-to and :func:`compute_url_prefix` all derive from it; the logout
#: script reads the user from the prefix's last segment and restates nothing.
#: Changing the value moves every mount and every URL an operator has saved.
#:
#: No trailing slash: the prefix form ``<root>/<user>`` is what
#: :func:`compute_url_prefix` returns and what every caller appends to.
URL_MOUNT_ROOT = "/u"


def url_mount_prefix(user: str) -> str:
    """Return the URL prefix of ``user``'s mount.

    The prefix is :data:`URL_MOUNT_ROOT` plus one path segment, with no
    trailing slash.

    ``user`` is spliced unescaped, so callers pass a name that has already
    cleared :data:`MOUNT_SEGMENT_RE` (as :func:`compute_url_prefix` checks) or
    the roster's
    :data:`~osprey.deployment.web_terminals.roster.USERNAME_CHARSET_RE`. The
    helper validates nothing, because each caller already refuses a bad name
    with its own message.

    Args:
        user: The mount segment naming the user.

    Returns:
        ``<URL_MOUNT_ROOT>/<user>``.
    """
    return f"{URL_MOUNT_ROOT}/{user}"


#: How many same-named session cookies the gate will weigh before giving up.
#: A page on a neighbouring host under the same registrable domain can set a
#: ``Domain``-scoped cookie of the same name, and a browser then sends both, in
#: an order the app does not control — so reading only the first hands that page
#: a lockout. Trying every copy is not the answer either: each costs a
#: constant-time comparison, so an unbounded list is unbounded work per request.
#:
#: What this bound buys is precise, and it is less than closing the lockout: it
#: caps the per-request work and raises the bar from one planted cookie to
#: :data:`MAX_SESSION_COOKIE_CANDIDATES` of them. The primitive is unchanged —
#: a page that can set one cookie of this name can set three — so an attacker
#: with that position still locks the operator out, just less cheaply. Three is
#: past what a legitimate browser ever sends (the app sets exactly one).
#:
#: Closing it properly means removing the shadowing primitive rather than
#: out-counting it: a ``__Host-`` name prefix, which a browser refuses to honour
#: unless the cookie is ``Secure``, ``Path=/`` and ``Domain``-less, on the https
#: shape only — paired with the same derivation for the cookie name nginx is
#: rendered with, so the two stay in step. Left as follow-up.
MAX_SESSION_COOKIE_CANDIDATES = 3

#: Methods that cannot change state, and so are not subject to the Origin check.
#: A cross-site ``GET`` can be *made* by a browser, but the attacker cannot read
#: the answer; a cross-site ``POST`` needs no answer to do damage.
SAFE_METHODS = frozenset({"GET", "HEAD", "OPTIONS"})

#: The request body types an HTML ``<form>`` can send — the three a browser
#: also lets a page send cross-origin without a CORS preflight. A form is the
#: one way a page makes a credentialed write without running script, so a
#: script-blocking CSP does not stop it, and a form posted from a page on this
#: app's own origin carries that origin and passes the Origin check. What it
#: cannot choose is its body type, so the gate refuses these three on every
#: admitted write (:meth:`WebAuthMiddleware._body_type_refused`) and every
#: mutating route takes a JSON body, or none. Media types only, lower case:
#: parameters such as ``charset`` or ``boundary`` are stripped before the
#: comparison.
FORM_BODY_TYPES: frozenset[str] = frozenset(
    {"application/x-www-form-urlencoded", "multipart/form-data", "text/plain"}
)

#: The header that admits a form-type body on a route in
#: :data:`FORM_BODY_ROUTES`. It is not a CORS-safelisted request header, so a
#: ``<form>`` cannot set it and a cross-origin script cannot send it without a
#: preflight nothing here grants; the first-party client that posts the
#: multipart body sets it. Its value is not checked beyond being non-blank.
FORM_UPLOAD_HEADER: str = "X-Osprey-Upload"

#: The ``(method, path)`` routes that take a form-type body by design, and only
#: with :data:`FORM_UPLOAD_HEADER`. All are ARIEL's: the multipart entry upload,
#: which carries files beside the entry fields, and the two draft routes that
#: take a logged screen's picture and record. Matched exactly on the path the
#: gate sees, so the header unlocks nothing else.
FORM_BODY_ROUTES: frozenset[tuple[str, str]] = frozenset(
    {
        ("POST", "/api/entries/upload"),
        ("POST", "/api/drafts/screen"),
        ("POST", "/api/drafts/files"),
    }
)

#: A proxied panel path: relayed by the web terminal to the panel's own app,
#: which keeps the body types it was built with. A first-party panel app runs
#: this same gate on its own routes, so the rule still holds there.
_PROXIED_PANEL_PREFIX = "/panel/"

#: Paths reachable with no credential at all, matched exactly.
#:
#: ``/health`` is the container healthcheck and the load balancer's probe, which
#: run before any credential exists. ``/static/session.html`` is the second page
#: a one-time token may be exchanged at — a browser that has no cookie yet has
#: to be able to land there, or there is no way to ever get one. Being exempt
#: does not skip the exchange: :class:`WebAuthMiddleware` reads a ``?token=``
#: before it short-circuits on this set, so a login URL pointing here still
#: trades the secret for a cookie rather than leaving it in the address bar.
#: Both are exact strings: ``/health/`` and ``/healthz`` are not exempt.
EXEMPT_PATHS: frozenset[str] = frozenset({"/health", "/static/session.html"})

#: Paths where a ``?token=`` query parameter may carry the operator secret to
#: bootstrap a session cookie, matched exactly. These are the two pages a login
#: URL can point a cookie-less browser at; :class:`WebAuthMiddleware` answers
#: the request itself, minting a session and redirecting to the token-stripped
#: URL, so every interface that installs the gate performs the exchange.
#:
#: The scope is deliberately narrow. A secret in a URL leaks — into access
#: logs, browser history and the ``Referer`` of the next request — so ``?token=``
#: authenticates **only a GET to one of these paths**, never an arbitrary route
#: or a mutating method. It authenticates exactly once, to hand out the cookie
#: that takes over from then on; it is not a universal credential. (Both entries
#: are also :data:`EXEMPT_PATHS` or unprotected navigation targets, so widening
#: this set is the only way to grant ``?token=`` reach — a route added elsewhere
#: cannot accidentally accept a URL-borne secret.)
TOKEN_EXCHANGE_PATHS: frozenset[str] = frozenset({"/", "/static/session.html"})

#: The static mounts :func:`osprey.interfaces._app_setup.configure_interface_app`
#: installs, in its order. Held as mount *paths* rather than as ready-made
#: prefixes so a test can walk ``app.routes`` and check the two lists agree — a
#: mount added there without an entry here would serve assets behind a gate that
#: the browser cannot pass while fetching them.
#:
#: These are CSS, JavaScript and fonts, served to a browser that is by
#: definition not yet authenticated on its first paint. Nothing here reads
#: process state or accepts input; the credential-bearing surface is ``/api`` and
#: the websockets, and none of it is under these prefixes.
STATIC_MOUNT_PREFIXES: tuple[str, ...] = ("/static/fonts", "/design-system", "/static")

#: The header every C-ASSETS response carries: first-party CSS, JavaScript and
#: fonts are readable from ANY origin, the opaque one (``Origin: null``) of an
#: agent-authored document included. Without it a ``<script type="module">`` or
#: a font that document imports is refused by the browser's CORS check, and the
#: page loses its theme, its Plotly re-theming and its fonts.
#:
#: ``*`` and nothing else: never ``Access-Control-Allow-Credentials``. A browser
#: refuses ``*`` together with credentials, so these paths can only ever be read
#: credential-less — which is all they need, because they are exempt from the
#: gate (:data:`STATIC_MOUNT_PREFIXES`, :func:`is_panel_asset_path`). Nothing
#: agent-writable is served under any C-ASSETS path; that is the property that
#: makes a wildcard read harmless.
ASSET_CORS_HEADERS: Mapping[str, str] = MappingProxyType({"Access-Control-Allow-Origin": "*"})

#: The panel-scoped sub-paths the hub answers from its OWN package for every
#: panel id, in ``/panel/<id>/<sub-path>/…``: the shared design system and the
#: shared fonts (``proxy_panel_design_system`` and ``proxy_panel_shared_fonts``
#: in the web terminal's proxy). The bytes are the hub's, whichever panel's
#: namespace asks, so they are as public as :data:`STATIC_MOUNT_PREFIXES`.
PANEL_ASSET_SUBPATHS: tuple[str, ...] = ("design-system", "static/fonts")

#: The static module trees of config-defined first-party panels, served by the
#: hub from the panel's own package directory rather than relayed to its
#: backend — panel id to the sub-paths under ``/panel/<id>/``. Keyed on
#: framework panel ids only: a runtime-registered or discovered panel's
#: ``/panel/<id>/static/…`` is agent-chosen bytes and stays behind the gate.
FIRST_PARTY_PANEL_STATIC: Mapping[str, tuple[str, ...]] = MappingProxyType(
    {"artifacts": ("static/js", "static/css")}
)

#: Where the hub answers an extension type's viewer module for the embedded
#: gallery: ``/panel/artifacts/viewers/<key>.js``, one segment ending ``.js``.
#: The bytes are the one file the type registry resolved for ``<key>`` at load
#: (installed facility code, never agent-written), so they are as public as
#: the gallery's own modules. Its own constant, not a
#: :data:`FIRST_PARTY_PANEL_STATIC` sub-path: those map onto package dirs.
FIRST_PARTY_PANEL_VIEWERS = "/panel/artifacts/viewers/"

#: The path segment that marks a C-CAP capability path:
#: ``/panel-static/<id>/~c/<cap>/…`` or ``/panel/<id>/~c/<cap>/…``. The ``~``
#: keeps it out of the space a panel id or a bundle file name is spelled in.
PANEL_CAP_SEGMENT = "~c"

#: The two panel trees a cap path may sit under: discovered bundles
#: (``/panel-static``) and runtime-registered panels (``/panel``).
PANEL_CAP_ROOTS: tuple[str, ...] = ("panel-static", "panel")

#: How much of a request body the panel-tier check will read before giving up
#: and calling the body unknowable. A panel registration is a few hundred bytes;
#: anything past this is not one, and reading it would let an unauthenticated
#: caller make the gate buffer arbitrary memory. Giving up fails *closed* — an
#: over-long body is treated as carrying a ``url``, which is operator-tier.
MAX_BODY_PEEK_BYTES = 64 * 1024

#: Close code for a websocket refused on a server that does not offer the
#: ``websocket.http.response`` extension. 1008 (policy violation) is honest
#: here: the credential was evaluated and rejected. It is the fallback only —
#: the extension gives the client a real 401 it can read, and uvicorn's
#: websockets implementation offers it.
WEBSOCKET_REFUSAL_CODE = 1008

_MISSING_DETAIL = "authentication required"
_INVALID_DETAIL = "invalid credential"
_TIER_DETAIL = "this route requires operator credentials"
_JUDGE_ROUTE_DETAIL = "a watchdog read credential reaches only its applications' read routes"
_ORIGIN_DETAIL = "cross-origin request refused"
_BODY_TYPE_DETAIL = "this route accepts a JSON body only"
_UNAVAILABLE_DETAIL = "authentication is not available; see the service log"

# --------------------------------------------------------------------------- #
# The audit vocabulary of the two HTTP emitters
# --------------------------------------------------------------------------- #

#: The surface :class:`WebAuthMiddleware` names on its own records: the gate,
#: not the route behind it. One surface for the whole gate rather than one per
#: refusal branch, so "who was turned away from this container, and why" is a
#: single file rather than a join across four.
WEB_AUTH_SURFACE: str = "web_auth"

#: The posture the gate stamps on its records. The gate governs *entry*: it
#: holds no posture store, spawns no session, and by the time it decides,
#: nothing has been written. ``sandbox`` is the honest reading of "this surface
#: changed nothing", and it is paired with
#: :data:`~osprey.audit.envelope.POSTURE_SOURCE_APP` so no reader mistakes it
#: for evidence about what the caller would have been allowed to do inside.
#: Same reasoning, same value, as the auth sidecar's own stamp.
WEB_AUTH_POSTURE: str = "sandbox"

#: The surface :class:`HttpAuditMiddleware` names: an admitted state-changing
#: HTTP request. Distinct from :data:`WEB_AUTH_SURFACE` because the two answer
#: different questions and an operator reads them for different reasons — one
#: file of things that were turned away, one of things that got through.
HTTP_MUTATION_SURFACE: str = "http_mutation"

#: The posture the mutation layer stamps. ``writes``, because that is what this
#: surface *is*: a request reaching this layer has passed the gate and is about
#: to change state, and stamping ``sandbox`` on it would describe the opposite
#: of what happened. As above, ``posture_source=app`` says the value is the
#: app's own stamp and not a session's posture — an interface app has none.
HTTP_MUTATION_POSTURE: str = "writes"

#: The statuses :meth:`WebAuthMiddleware._refuse` files a record for.
#:
#: ``401`` and ``403`` are decisions *about the caller* — a credential was
#: evaluated, or an origin was compared, and the answer was no. ``503`` is the
#: gate saying it cannot run at all: it names no decision about the request, it
#: is already an ``ERROR`` on the service log, and filing it here would put a
#: deployment fault in the column an operator reads for caller behaviour.
AUDITED_REFUSAL_STATUSES: frozenset[int] = frozenset({401, 403})

#: The machine-ish reason each refusal detail is filed under.
#:
#: Keyed on the detail constants rather than on the status, because the status
#: is two values and the causes are four: an absent credential and an invalid
#: one are both ``401`` and are not the same event to an operator watching a
#: deployment. Keyed on the constants rather than re-spelled, so a reworded
#: message cannot silently drop its records into the fallback.
REFUSAL_REASONS: dict[str, str] = {
    _MISSING_DETAIL: "missing_credential",
    _INVALID_DETAIL: "invalid_credential",
    _TIER_DETAIL: "tier_refused",
    _ORIGIN_DETAIL: "origin_mismatch",
}

#: Where a refusal lands when its detail is not in :data:`REFUSAL_REASONS`.
#: Unreachable today (the gate's whole audited vocabulary is mapped, and a test
#: pins that); it exists so that a fifth refusal added without a mapping is
#: recorded uselessly rather than not at all.
REASON_UNCATEGORIZED: str = "refused"

#: An admitted state-changing request that the route answered successfully.
REASON_MUTATION: str = "mutation"

#: An admitted state-changing request that the *route* then refused. The gate
#: let it in; something further in did not. Recorded as a refusal rather than
#: as an admission, because a layer that stamped everything it admitted
#: ``allowed`` would overwrite the decision the inner layer actually made.
REASON_ROUTE_REFUSED: str = "route_refused"

#: An admitted state-changing request the route never answered — it raised
#: before producing a status. The *decision* stays ``allowed``, which is the
#: truth (the gate let it in and it ran), but the reason says on its own that
#: no answer was produced. Given its own word rather than folded into
#: :data:`REASON_MUTATION` because ``decision``/``reason`` is the pair an
#: operator scans, and "admitted and succeeded" versus "admitted and blew up"
#: should not require also parsing ``detail`` for ``status=none``.
REASON_MUTATION_UNANSWERED: str = "mutation_unanswered"

#: Names *who proved* the login behind an authorized request, as nginx forwards
#: it from the auth sidecar's ``auth_request`` answer. In a password session
#: that is the roster username; in an OIDC session it is the provider's
#: subject, which names a person and not a roster card — see
#: :data:`AUDIT_ACCOUNT_HEADER` for the card itself.
#:
#: Spelled here rather than imported from
#: :mod:`osprey.services.auth_sidecar.identity_headers`, which owns it: an
#: interface app has no business pulling a service package into its import
#: closure for four string constants. ``tests/interfaces/test_http_audit_emitters.py``
#: pins the four spellings against each other, the same trade the rest of the
#: audit work makes for a cross-package constant.
AUDIT_SUBJECT_HEADER: str = "X-Osprey-Auth-Subject"

#: Names the roster account an authorized request is on — the card ``/verify``
#: checked the session against, and the one this container can compare with the
#: user it believes it is serving. Coincides with :data:`AUDIT_SUBJECT_HEADER`
#: in a password session, where the roster username *is* the proof, and
#: diverges in an OIDC session, where a shared card may be opened by any of
#: several people. Absent from an older sidecar image that does not emit it.
AUDIT_ACCOUNT_HEADER: str = "X-Osprey-Auth-Account"

#: Names the role that account holds. Absent means *no* role, never a default
#: one — the deny-safe reading the sidecar documents.
AUDIT_ROLE_HEADER: str = "X-Osprey-Auth-Role"

#: Names where that role came from — ``roster`` or ``claim``, the sidecar's
#: closed vocabulary. Decoded under the same bound as the other two, so a
#: value the ledger would refuse cannot reach a screen instead. The ledger
#: reads it and does not record it: what a login granted is the sidecar's
#: own record, and this gate has never re-stated it.
AUDIT_ROLE_SOURCE_HEADER: str = "X-Osprey-Auth-Role-Source"

#: The ``detail`` key naming the *account* a request arrived authorized as, as
#: forwarded by nginx from the sidecar's answer.
#:
#: Spelled ``account`` and not ``subject`` on purpose. The envelope's top-level
#: ``subject`` on these two surfaces is the **route** (``"POST /api/config"``),
#: while the auth sidecar's own emitter puts the **account** in its top-level
#: ``subject``. One word would therefore have meant two things across the
#: epic's surfaces — and both of them inside a single HTTP record, one level
#: apart. ``account`` collides with neither.
AUDIT_ACCOUNT_KEY: str = "account"

#: The ``detail`` key naming this container's own user, present **only** when
#: the forwarded account is not it. Its presence *is* the mismatch signal.
AUDIT_EXPECTED_ACCOUNT_KEY: str = "expected_account"

#: The ``detail`` key naming *who proved* the login, when that is not the
#: account itself — the OIDC subject on a shared card.
#:
#: Spelled ``oidc_subject`` and deliberately **not** ``identity``. The audit
#: writer owns ``identity`` for the ledger's directory component, so a key of
#: that name inside ``detail`` would put one word on two different things in
#: the same record — the folder a record is filed under, and a person named
#: inside it. ``subject`` was unavailable for the reason
#: :data:`AUDIT_ACCOUNT_KEY` records: the envelope's top-level ``subject`` on
#: these surfaces is the route.
AUDIT_OIDC_SUBJECT_KEY: str = "oidc_subject"

#: The longest forwarded identity value that may be recorded verbatim.
#:
#: Comfortably above anything real — an OIDC ``sub`` is a short URL-safe
#: identifier and a role is constrained to ``USERNAME_CHARSET_RE`` by the
#: render-time lint — and far below
#: :data:`~osprey.audit.envelope.MAX_DETAIL_CHARS`, which is the point. The
#: envelope truncates ``detail`` silently, so an unbounded caller-chosen value
#: could fill it and push :data:`AUDIT_EXPECTED_ACCOUNT_KEY` off the end,
#: making a forged header read in the ledger as an ordinary admitted request.
#: Bounding the value at the emitter means every conditional key the emitter
#: appends survives, whatever a caller sends.
MAX_FORWARDED_VALUE_CHARS: int = 128

#: What a forwarded subject or role is recorded as when it could not have come
#: from the sidecar. The headers arrive over the wire and nothing upstream of
#: this gate is obliged to have produced them, so a value outside the sidecar's
#: printable-ASCII contract is *named* as unusable rather than copied into a
#: record an operator will read as an identifier.
UNSAFE_FORWARDED_VALUE: str = "<unsafe>"

#: The method an audit record names for a websocket, which has none. Matches
#: the spelling :meth:`WebAuthMiddleware._log_origin_refusal` already uses, so
#: a log line and a ledger line about the same refusal read the same.
WEBSOCKET_METHOD: str = "WEBSOCKET"

#: The detail value standing in for a status that never arrived — the route
#: raised before it answered. Spelled rather than omitted: a record whose
#: ``status`` key is missing reads like an older record, while one that says
#: ``none`` says what happened.
_STATUS_NONE = "none"

#: ``scheme`` in a websocket scope is ``ws``/``wss``; the ``Origin`` a browser
#: sends for that handshake is the *page's*, which is ``http``/``https``.
_ORIGIN_SCHEME = {"ws": "http", "wss": "https"}

#: The port each scheme leaves out when an origin is serialized.
_DEFAULT_ORIGIN_PORTS = {"http://": ":80", "https://": ":443"}


def _normalize_origin(origin: str) -> str:
    """Put an origin in the serialization a browser would have written.

    A browser lower-cases the scheme and host and **elides the scheme's default
    port** (RFC 6454 / WHATWG URL): a page served from ``http://host:80`` sends
    ``Origin: http://host``. Nothing on the app's side does that. The deployment
    renderer writes ``http://<fqdn>:<nginx_port>`` with the port always explicit
    when TLS is off, so ``nginx_port: 80`` declares an origin no browser will
    ever send; the single-user ``Host`` fallback carries whatever port the
    client happened to type. Comparing the two raw refuses every mutating
    request while the interface still loads, which reads as a broken app rather
    than as a configuration mismatch.

    Normalizing here rather than at each producer is deliberate: this is the one
    place both sides meet, and it also covers a hand-written
    :data:`EXTERNAL_ORIGIN_ENV`. Only the *default* port is dropped, and only
    for its own scheme — ``http://host:443`` and ``https://host:80`` keep
    theirs, and a genuinely different port still fails to match.
    """
    value = origin.strip().lower()
    for scheme, default_port in _DEFAULT_ORIGIN_PORTS.items():
        if value.startswith(scheme) and value.endswith(default_port):
            return value[: -len(default_port)]
    return value


def session_cookie_name(port: int | str | None = None, *, prefix: str | None = None) -> str:
    """Return the browser session cookie's name for a given server port.

    Args:
        port: The settled port. ``None`` reads :data:`WEB_PORT_ENV`, which is
            how both this middleware and the token-exchange route reach the same
            name without being told it.
        prefix: The explicit URL prefix (:data:`URL_PREFIX_ENV`) the app is
            served under. ``None`` reads it, as :func:`explicit_url_prefix`
            does; ``""`` is a caller stating there is none, which is what a
            render for another host's container passes, since this process's
            environment says nothing about that container.

    Returns:
        ``osprey_terminal_session_<port>``, or the bare
        :data:`SESSION_COOKIE_BASE` when no port is known or the value is not a
        plain number. The fallback matters more than it looks: a cookie *name*
        is a token, and a stray value from the environment could otherwise
        produce a name no browser will store, leaving the exchange silently
        unable to hand out sessions.

        Under an explicit prefix the name gains ``_<12 hex digits>`` of the
        prefix's SHA-256. That front door is a shared origin — a JupyterHub
        serves every user's server from one host, each with the same choice of
        port — so a name keyed by the port alone would be one name for two
        users' terminals, each overwriting the other's session in a browser
        that holds both. The digest is a token whatever the prefix spells. The
        ``/u/<user>`` shape needs no suffix: its render allocates every user a
        port of their own, and nginx forwards the cookie by the name the render
        derived.
    """
    if port is None:
        port = os.environ.get(WEB_PORT_ENV, "")
    if prefix is None:
        prefix = explicit_url_prefix()
    text = str(port).strip()
    name = f"{SESSION_COOKIE_BASE}_{text}" if text.isdigit() else SESSION_COOKIE_BASE
    if prefix:
        name = f"{name}_{hashlib.sha256(prefix.encode('utf-8')).hexdigest()[:12]}"
    return name


def session_cookie_path() -> str:
    """The ``Path`` every ``Set-Cookie`` for the session cookie carries.

    ``<prefix>/`` under an explicit prefix (:data:`URL_PREFIX_ENV`), so the
    browser sends the session to this app's own mount and to nothing else on a
    shared origin — not the hub, not another user's server. Everything the
    browser asks this app for is under that mount: pages, ``/api``, the
    websockets and ``/panel`` all go through the prefix. ``/`` otherwise,
    unchanged: the ``/u/<user>`` shape's nginx forwards the cookie by name and
    its auth sidecar shares the root, and a single-origin server has no mount.

    The exchange that sets the cookie and the logout that expires it both take
    the path from here; a delete on another path would leave the cookie in
    place.
    """
    prefix = explicit_url_prefix()
    return f"{prefix}/" if prefix else "/"


def compute_url_prefix() -> str:
    """Compute the per-container URL path prefix for multi-user deployments.

    Multi-user deployments run one container per user behind a shared nginx
    front door, each mounted at ``/u/<user>/``. nginx **strips** that prefix
    before proxying, so the app itself only ever sees bare paths — which means
    every URL the app hands *back* to a browser (a redirect ``Location``, an
    injected asset URL) has to put the prefix on again by hand.

    This lives here, next to the gate, because the gate is the first component
    to need it: the ``?token=`` exchange answers with a ``Location``, and a bare
    one would send the browser to the front door's root instead of back into the
    user's own mount. The Web Terminal's routes and templates import both
    halves from here too, so there is one implementation rather than two.

    A name outside :data:`MOUNT_SEGMENT_RE` is refused rather than spelled.
    There is no mount it could name: nginx routes the container under the
    literal name and admits only that class in front of it, so the front door
    has no location to match, and the name reaches a header value on every
    proxied panel hop — where a client that encodes headers as ASCII fails the
    request outright. Refusing costs the container its start, which is where a
    misconfigured name is cheapest to read: the alternative is a deployment that
    boots, serves its own pages, and answers 500 for every panel.

    A front door of another shape states the whole prefix instead, in
    :data:`URL_PREFIX_ENV` — JupyterHub's ``jupyter-server-proxy`` mounts this
    app at ``<JUPYTERHUB_SERVICE_PREFIX>proxy/<port>`` and strips it the same
    way. That variable wins when both are set; see :func:`_explicit_url_prefix`
    for what it may hold. It is not derived from ``JUPYTERHUB_SERVICE_PREFIX``
    here: that variable is set in every process a Jupyter server starts,
    including a terminal whose operator reaches this app over a tunnel at the
    root, and the rest of the mount (``proxy/<port>`` or a named entry) is the
    proxy's configuration, not anything this process can see.

    Returns:
        The :data:`URL_PREFIX_ENV` prefix, normalised, when that is set and
        non-empty; else :func:`url_mount_prefix` of the user when
        :data:`TERMINAL_USER_ENV` is set and non-empty; otherwise ``""``, which
        makes every application of it a no-op and preserves single-origin/dev
        behaviour exactly.

    Raises:
        ValueError: If either variable holds what a prefix cannot spell. The
            message names the variable, the value and the rule, because the
            operator who set it is the only one who can change it.
    """
    explicit = explicit_url_prefix()
    if explicit:
        return explicit
    user = os.environ.get(TERMINAL_USER_ENV, "").strip()
    if not user:
        return ""
    if not MOUNT_SEGMENT_RE.fullmatch(user):
        raise ValueError(
            f"{TERMINAL_USER_ENV}={user!r} must match {MOUNT_SEGMENT_RE.pattern!r}: "
            "the name is spliced unescaped into this container's URL mount and into "
            "the forwarded-prefix header of every proxied panel request, and a "
            "character outside that class routes to nothing at the front door and "
            "fails the panel hop. Rename the account, or unset the variable to serve "
            "at the root."
        )
    return url_mount_prefix(user)


def explicit_url_prefix() -> str:
    """The :data:`URL_PREFIX_ENV` prefix, normalised, or ``""`` when it is unset or blank.

    Only the explicitly stated prefix, never the ``/u/<user>`` one: the session
    cookie's path and name are scoped by this (see :func:`session_cookie_path`),
    and the multi-user shape keeps its cookie exactly as nginx expects it.

    Raises:
        ValueError: On a value :func:`_explicit_url_prefix` refuses.
    """
    value = os.environ.get(URL_PREFIX_ENV, "").strip()
    return _explicit_url_prefix(value) if value else ""


def _explicit_url_prefix(value: str) -> str:
    """Normalise and check a :data:`URL_PREFIX_ENV` value.

    The value must be root-absolute. Trailing slashes are dropped, because
    every caller appends a root-absolute path to the prefix — so
    ``JUPYTERHUB_SERVICE_PREFIX``'s own trailing ``/`` may be pasted in as it
    is — and a value that is nothing but slashes is the root, ``""``.

    Every segment between the slashes must clear :data:`MOUNT_SEGMENT_RE`, for
    the reasons that class gives a user name: the prefix is spliced unescaped
    into URL paths and into header values (``x-forwarded-prefix``, the token
    exchange's ``Location``), and a segment that starts with an alphanumeric
    cannot be ``.`` or ``..``. Requiring every segment to be non-empty also
    refuses ``//`` anywhere, so the prefix can never read as protocol-relative.

    Raises:
        ValueError: On a value that is not root-absolute or holds a segment
            outside the class.
    """
    if not value.startswith("/"):
        raise ValueError(
            f"{URL_PREFIX_ENV}={value!r} must start with '/': it is the path this "
            "app is served under, as the browser sees it, e.g. "
            "'/jupyter/user/alice/proxy/<port>'."
        )
    trimmed = value.rstrip("/")
    if not trimmed:
        return ""
    segments = trimmed[1:].split("/")
    if not all(MOUNT_SEGMENT_RE.fullmatch(segment) for segment in segments):
        raise ValueError(
            f"{URL_PREFIX_ENV}={value!r}: every segment between the slashes must "
            f"match {MOUNT_SEGMENT_RE.pattern!r}. The prefix is spliced unescaped "
            "into URL paths and into the forwarded-prefix header of every proxied "
            "panel request, so an empty, dot or percent-encoded segment, or a "
            "character outside that class, cannot be carried."
        )
    return trimmed


def apply_url_prefix(prefix: str, path: str) -> str:
    """Prepend ``prefix`` to ``path`` unless it must pass through unchanged.

    An already-absolute URL (``http://``, ``https://``, protocol-relative
    ``//``) is never touched so an external URL is never corrupted, and an
    empty prefix is a byte-identical no-op (single-origin/dev behavior).

    The browser-side ``withPrefix()`` in ``static/js/api.js`` additionally
    guards non-root-absolute and already-prefixed inputs, which server-side
    callers never produce — that asymmetry is deliberate, not drift.
    """
    if not prefix or path.startswith(("http://", "https://", "//")):
        return path
    return f"{prefix}{path}"


#: The ``<html>`` attribute a served document carries its storage scope in.
#: ``design_system/static/js/storage-scope.js`` (and the three boot scripts that
#: mirror it) is the reader.
STORAGE_SCOPE_ATTRIBUTE = "data-osprey-storage-scope"

#: The ``<html>`` attribute a served document carries the facility time zone in.
#: ``design_system/static/js/facility-time.js`` is the reader.
FACILITY_TIMEZONE_ATTRIBUTE = "data-facility-timezone"


def resolve_storage_scope(terminal_user: str | None) -> str:
    """Resolve the per-user namespace for the browser's ``localStorage``.

    Multi-user deployments put one container per user behind a shared nginx
    front door at ``/u/<user>/`` — **same origin**, so every user shares one
    ``localStorage``. Without a namespace, one user's dock layout, rail
    position, palette history and active PTY session id are read and
    overwritten by the next user to log in on that browser.

    The namespace is decided here rather than in the browser: the served
    documents stamp it onto ``<html data-osprey-storage-scope>`` and every JS
    storage site reads it from there, so no client-side code has to parse
    ``location.pathname`` to work out which mount it is running under (a page
    fetched through a rewriting proxy, or opened at a path nginx normalised,
    would parse the wrong answer out of it).

    Reads the same value :func:`compute_url_prefix` reads, with the same
    blank-means-unset rule, so the scope and the ``/u/<user>`` prefix can never
    name different users. The hub's own pages and the panel proxy both stamp
    from this function, so every document on a mount names the same person.

    Args:
        terminal_user: The deployment's mount user (``OSPREY_TERMINAL_USER``,
            as captured on ``app.state.terminal_user``). ``None``, empty or
            blank is a single-user/dev deployment.

    Returns:
        The namespace token, or ``""`` when there is no mount user. Callers
        must render the attribute **only** for a truthy result: an empty
        ``data-osprey-storage-scope=""`` reads as "scoped to nothing" rather
        than "unscoped", and single-user markup must stay exactly as it was.
    """
    return str(terminal_user or "").strip()


def is_exempt_path(path: str) -> bool:
    """Whether ``path`` is reachable without a credential.

    Exactly :data:`EXEMPT_PATHS`, plus anything under a
    :data:`STATIC_MOUNT_PREFIXES` mount. A prefix matches the mount path itself
    or a path below it — ``/static`` and ``/static/app.css`` are exempt,
    ``/static-secrets`` is not, because a bare ``startswith`` would hand every
    path that merely begins with those characters an unauthenticated route.

    A path carrying a ``..`` segment is never exempt, checked here rather than
    left to the router. ``/static/../api/config`` begins with ``/static/`` and
    would otherwise clear the gate as a static asset, even though the segment it
    resolves to is an operator route. Downstream normalisation happens to 404 it
    today, but this module's guarantee is that the gate's *own* matching cannot
    be talked past — it must not depend on a later component remembering to
    normalise. Both a percent-encoded ``..`` and a bare one are covered: the
    ASGI ``path`` is already percent-decoded, so ``%2e%2e`` arrives here as
    ``..``.
    """
    if ".." in path.split("/"):
        return False
    if path in EXEMPT_PATHS:
        return True
    return any(path == prefix or path.startswith(f"{prefix}/") for prefix in STATIC_MOUNT_PREFIXES)


#: The methods a hub-local panel asset route answers; see :func:`is_panel_asset_path`.
_ASSET_METHODS = frozenset({"GET", "HEAD"})


def is_panel_asset_path(path: str) -> bool:
    """Whether ``path`` is a hub-local C-ASSETS path under ``/panel/<id>/``.

    True for ``/panel/<id>/<sub>/<rest>`` where ``<sub>`` is one of
    :data:`PANEL_ASSET_SUBPATHS` (any well-formed ``<id>``), or one of the
    :data:`FIRST_PARTY_PANEL_STATIC` sub-paths of that one panel id, or
    exactly ``<prefix><key>.js`` under :data:`FIRST_PARTY_PANEL_VIEWERS`. The
    sub-path must be followed by ``/``: the bare ``/panel/<id>/design-system``
    is not answered by the hub's local route — the proxy's catch-all would
    relay it to the panel's backend — so it is never exempt.

    ``<id>`` must match :data:`MOUNT_SEGMENT_RE` in full, which is also what
    keeps an id that would be interpolated into a rewritten body from carrying
    a quote or a backslash. A ``..`` segment is never exempt, for the reason
    :func:`is_exempt_path` gives.

    The gate consults this only for an ``http`` ``GET``/``HEAD``: the local
    routes answer those methods alone, and any other method (or a websocket)
    on the same path falls through to the proxy's catch-all, which must stay
    gated.
    """
    parts = path.split("/")
    if ".." in parts or len(parts) < 5 or parts[0] != "" or parts[1] != "panel":
        return False
    if path.startswith(FIRST_PARTY_PANEL_VIEWERS):
        name = path.removeprefix(FIRST_PARTY_PANEL_VIEWERS)
        return "/" not in name and name.endswith(".js") and len(name) > len(".js")
    panel_id = parts[2]
    if MOUNT_SEGMENT_RE.fullmatch(panel_id) is None:
        return False
    rest = "/".join(parts[3:])
    subpaths = (*PANEL_ASSET_SUBPATHS, *FIRST_PARTY_PANEL_STATIC.get(panel_id, ()))
    return any(rest.startswith(f"{sub}/") for sub in subpaths)


def is_panel_cap_path(path: str) -> bool:
    """Whether ``path`` is a C-CAP capability path, admitted by its cap and not the cookie.

    True for ``/<root>/<id>/~c/<cap>/<rest>`` where ``<root>`` is one of
    :data:`PANEL_CAP_ROOTS`, ``<id>`` and ``<cap>`` match
    :data:`MOUNT_SEGMENT_RE` in full, and the cap is followed by ``/`` (the
    form the hub mints; the bare ``…/~c/<cap>`` is not a cap path and stays
    gated). A ``..`` segment is never exempt, for the reason
    :func:`is_exempt_path` gives.

    Exempting the path from the gate is safe only because every route that
    answers under it validates the cap itself
    (:mod:`osprey.interfaces.web_terminal.panel_cap`) and serves only that one
    panel's bytes. Every method and the websocket upgrade are exempt alike: the
    cap is the credential for all of them, and a websocket under a cap path is
    the one ``Origin: null`` handshake the gate does not refuse.
    """
    parts = path.split("/")
    if ".." in parts or len(parts) < 6 or parts[0] != "":
        return False
    root, panel_id, marker, cap = parts[1:5]
    return (
        root in PANEL_CAP_ROOTS
        and marker == PANEL_CAP_SEGMENT
        and MOUNT_SEGMENT_RE.fullmatch(panel_id) is not None
        and MOUNT_SEGMENT_RE.fullmatch(cap) is not None
    )


def _scope_headers(scope: Scope) -> dict[str, str]:
    """Decode an ASGI scope's headers into a lower-cased mapping.

    ``latin-1`` because that is what ASGI specifies and because it cannot fail:
    a header here is unauthenticated input that may hold any byte at all,
    including a NUL, and a decode error would turn a forged header into a 500
    where a refusal belongs.

    Repeats keep the first value, except ``cookie``, whose repeats are joined
    the way a single header would have carried them — HTTP/2 clients are allowed
    to split the cookie header, and dropping the second half would make a valid
    session look absent.
    """
    headers: dict[str, str] = {}
    for raw_name, raw_value in scope.get("headers") or ():
        name = raw_name.decode("latin-1").lower()
        value = raw_value.decode("latin-1")
        if name not in headers:
            headers[name] = value
        elif name == "cookie":
            headers[name] = _join_cookie_headers((headers[name], value))
    return headers


# --------------------------------------------------------------------------- #
# The audit emitters both HTTP layers share
# --------------------------------------------------------------------------- #


def _audit_subject(scope: Scope) -> str:
    """What an audit record on this connection says was acted on.

    ``"<METHOD> <path>"`` — the route, which is an identifier, never a body or
    a query string, which are values. A websocket has no method, so it is
    named :data:`WEBSOCKET_METHOD`, matching what the origin-refusal log line
    has always called one.
    """
    if scope.get("type") == "websocket":
        method = WEBSOCKET_METHOD
    else:
        method = (scope.get("method") or "?").upper()
    return f"{method} {scope.get('path') or '?'}"


def _recordable(value: str) -> bool:
    """Whether a forwarded identity value may be recorded as an identifier.

    Printable ASCII, no space anywhere, and at most
    :data:`MAX_FORWARDED_VALUE_CHARS` characters. The first two are the
    sidecar's own contract for all four identity headers (see
    :mod:`osprey.services.auth_sidecar.identity_headers`, which refuses to mint
    or emit anything outside printable ASCII, or anything space-padded); two
    rules are added for this ledger. A value carrying an *interior* space
    cannot be written into a space-separated ``key=value`` detail without
    becoming two fields. And a value long enough to fill ``detail`` would push
    the keys appended after it past the envelope's silent truncation — so the
    one input a forger fully controls would be the one that erases the mismatch
    marker from the record. Nothing real is lost by either: an OIDC ``sub`` is
    a short URL-safe identifier, a roster account and a role name are both
    constrained to ``USERNAME_CHARSET_RE`` by the render-time lint, and a role
    source is one of two framework constants.

    A value that fails this did not come from the sidecar, or cannot be written
    down unambiguously; either way, copying it verbatim would put a forged or
    unreadable string into the column an operator reads as an identifier.
    """
    return (
        bool(value)
        and len(value) <= MAX_FORWARDED_VALUE_CHARS
        and all("\x20" < char <= "\x7e" for char in value)
    )


class ForwardedIdentity(NamedTuple):
    """What nginx forwarded about the login behind one request.

    A named tuple rather than four positional values because ``subject`` and
    ``account`` answer two questions that read alike and are not the same one:
    *who proved the login* and *whose roster card the request is on*. Every
    reader here says which it meant.

    Attributes:
        subject: Who proved the login — the OIDC provider's subject, or the
            roster username in a password session.
        account: The roster account the request is on. ``None`` from a sidecar
            image that predates the header; readers fall back to ``subject``.
        role: The privilege that account holds, or ``None`` for no role.
        role_source: ``roster`` or ``claim``, present only beside a role.
    """

    subject: str | None
    account: str | None
    role: str | None
    role_source: str | None


def forwarded_identity(headers: Mapping[str, str]) -> ForwardedIdentity:
    """The :class:`ForwardedIdentity` nginx forwarded on this request, if any.

    Each field is ``None`` when its header is absent or empty — the sidecar
    omits a header it has no value for, so absence is a state of its own and
    must not be flattened into a blank string. ``account`` is additionally
    ``None`` against a sidecar image built before that header existed, which is
    why a reader comparing accounts has to keep a subject fallback. A value
    that fails :func:`_recordable` becomes :data:`UNSAFE_FORWARDED_VALUE`:
    present, and named as unusable.

    Public because it is the ONE decoder for these headers: the audit emitters
    record the account and the role it returns, and the web terminal's page
    shows the role and where it came from. A second reader with its own bound
    would let a value the ledger refuses reach the screen, or the reverse.
    ``headers`` is read by lower-cased name, so a plain dict of lower-cased
    keys and Starlette's case-insensitive ``Headers`` both work.
    """
    resolved: list[str | None] = []
    for header in (
        AUDIT_SUBJECT_HEADER,
        AUDIT_ACCOUNT_HEADER,
        AUDIT_ROLE_HEADER,
        AUDIT_ROLE_SOURCE_HEADER,
    ):
        raw = (headers.get(header.lower()) or "").strip()
        if not raw:
            resolved.append(None)
        elif _recordable(raw):
            resolved.append(raw)
        else:
            resolved.append(UNSAFE_FORWARDED_VALUE)
    return ForwardedIdentity(*resolved)


def _container_user() -> str:
    """The single user this container was rendered for, or ``""``.

    Empty in every shape that is not the multi-user deployment — the laptop,
    a framework service, the dispatch worker — where there is no per-user
    container and so nothing for a forwarded subject to disagree with.
    """
    return os.environ.get(TERMINAL_USER_ENV, "").strip()


def _audit_detail(scope: Scope, headers: dict[str, str], **extra: str) -> tuple[str, str | None]:
    """The record's ``detail`` string and the role to put in its own field.

    ``detail`` is a space-separated run of ``key=value`` identifiers, which is
    what makes it greppable without being parsed. Three keys come from the
    forwarded identity, and each says something by being there — or by not:

    * :data:`AUDIT_ACCOUNT_KEY` — the roster **account** the request is on,
      present whenever nginx named an identity at all. Not spelled ``subject``:
      on these surfaces the envelope's own ``subject`` field is the route.
    * :data:`AUDIT_EXPECTED_ACCOUNT_KEY` — this container's own user, present
      **only** when the forwarded account is not it. Its presence *is* the
      mismatch: one user's authorization arrived at another user's container.
    * :data:`AUDIT_OIDC_SUBJECT_KEY` — *who proved* the login, present only
      when that is not the account itself. A password session on a user's own
      card, where the roster username is the proof, gains no key; on a shared
      card the key holds the opener's roster name, whichever the method; an
      OIDC session records the provider's subject beside the card it opened.

    **The comparison is on the account, never on the subject.** Under
    ``auth.method: oidc`` the subject is the IdP's assertion about a person —
    an opaque id or an email — while ``OSPREY_TERMINAL_USER`` is the roster
    name of the card, so comparing those two disagreed by construction and
    marked every request of every card as a mismatch. Only
    :data:`AUDIT_ACCOUNT_HEADER` names something this container can be the
    container *for*. When that header is absent — a deployment pinning a
    sidecar image built before it existed — the subject is compared exactly as
    it was before, so such a deployment keeps its old behaviour rather than
    losing the check altogether.

    The mismatch key is written *before* the account it disagrees with. Each
    forwarded value is bounded at :data:`MAX_FORWARDED_VALUE_CHARS`, so nothing
    a caller sends can reach the envelope's ``detail`` truncation today;
    writing the marker first means that stays true however the ``extra`` keys
    grow, and putting the subject *last* keeps the same true of the account.

    The mismatch is recorded and logged, never enforced. Refusing on it would
    be a behaviour change smuggled in under an audit heading, and the gate has
    never treated these headers as a credential.
    """
    forwarded = forwarded_identity(headers)
    subject, role = forwarded.subject, forwarded.role
    # The account when the sidecar named one, else the subject — which is what
    # the account header carries in a password session anyway, and is the whole
    # of the fallback against an older image.
    account = forwarded.account if forwarded.account is not None else subject
    parts = [f"{key}={value}" for key, value in extra.items()]
    if account is not None:
        container_user = _container_user()
        if container_user and account != container_user:
            parts.append(f"{AUDIT_EXPECTED_ACCOUNT_KEY}={container_user}")
            logger.warning(
                "Forwarded account %r does not name this container's user %r on %s; "
                "recorded, not refused",
                account,
                container_user,
                _audit_subject(scope),
            )
        parts.append(f"{AUDIT_ACCOUNT_KEY}={account}")
        if subject is not None and subject != account:
            parts.append(f"{AUDIT_OIDC_SUBJECT_KEY}={subject}")
    return " ".join(parts), role


def _emit_audit_record(build: Callable[[], dict[str, Any] | None]) -> None:
    """File one record in the unified ledger. Never raises, never blocks.

    Both HTTP emitters funnel through here for the same reason the writer has
    its own never-raises boundary: an unwritable audit zone must degrade the
    trail rather than turn a served request into a 500, and the gate in
    particular must be able to refuse a caller even when it cannot say so in
    the ledger.

    **The fields are built by** ``build``, **not passed in**, so that the whole
    of an emitter's work happens inside this boundary — header decoding, detail
    assembly and the mismatch ``WARNING`` included, not just the write. A
    builder run by its caller would leave those outside: on the gate a raise
    there turns a ``401`` into a propagating exception, and on the mutation
    layer, where the call is made from a ``finally``, it both masks the route's
    own exception and turns an already-served ``200`` into a ``500``. Those are
    the two outcomes the module docstring rules out, so the boundary has to
    enclose everything, not the last step. Returning ``None`` from ``build``
    means "nothing to file" and writes nothing.

    The writer is imported *inside* the call rather than at module scope. This
    module is in the import closure of every interface app and of the auth
    sidecar's own harness, and both are held to what they may drag in; the
    lookup is a ``sys.modules`` hit after the first request.
    """
    try:
        fields = build()
        if fields is None:
            return
        from osprey.audit.writer import record

        # ``actor`` is the writer's to fill: it resolves the same ladder the
        # ledger directory is keyed on, so the two cannot drift.
        record(**fields)
    except Exception:  # the audit trail degrades; the request does not.
        logger.warning("Could not file an HTTP audit record", exc_info=True)


def _join_cookie_headers(values: Iterable[str]) -> str:
    """Concatenate repeated ``Cookie`` headers into the one header they mean.

    HTTP/2 clients are allowed to split the cookie header, and the halves mean
    exactly what a single header carrying them in order would. Spelled once so
    that no reader of an untrusted request can rejoin them differently — see
    :func:`read_cookie_candidates`.
    """
    return "; ".join(values)


def read_cookie_candidates(header_values: Iterable[str], name: str) -> list[str]:
    """Return the values a request's ``Cookie`` headers carry under ``name``.

    The raw-headers form of :func:`read_cookies`, for a caller holding the list
    of headers a request arrived with rather than the single joined header
    :func:`_scope_headers` hands the gate. Rejoining is not optional and not the
    caller's to get right: a reader that took only the first header would miss a
    session an HTTP/2 browser really sent, and a reader that rejoined them its
    own way could offer a different set of candidates than the gate accepted —
    which is how a credential ends up admitted on every request and revoked by
    no logout.
    """
    return read_cookies(_join_cookie_headers(header_values), name)


def read_cookies(header: str | None, name: str) -> list[str]:
    """Return the values a ``Cookie`` header carries under ``name``, in order.

    Hand-parsed rather than handed to :mod:`http.cookies`, which raises on input
    it dislikes and silently drops the rest of a header after a segment it
    cannot parse. A cookie header is written by whoever is calling, so the only
    acceptable behaviour on malformed input is "this credential is absent" —
    never an exception, and never losing a well-formed cookie because a
    neighbouring one was junk.

    **A list rather than the first match**, capped at
    :data:`MAX_SESSION_COOKIE_CANDIDATES`. A browser can be made to send two
    cookies of the same name — a page on a sibling host under the same
    registrable domain sets a ``Domain``-scoped one, and the browser then sends
    it alongside the app's own host-scoped cookie, in an order the app does not
    control. Taking only the first would let that page shadow a live session
    permanently, which is a lockout an operator has no way to diagnose. The cap
    is what keeps the alternative honest: each candidate costs one constant-time
    comparison, so the work per request stays bounded by a constant instead of
    by the length of an attacker-written header.

    **Public, and deliberately so.** The logout route
    (``web_terminal/routes/websocket.py``) has to revoke exactly the candidates
    this gate would accept, so it reaches this primitive — through
    :func:`read_cookie_candidates`, which rejoins the raw headers first — rather
    than deriving its own. Two readers of the same untrusted header that
    disagree about even one shape is how a credential ends up admitted by the
    gate and never revoked by logout — so what this returns, repeats included,
    is a contract an external caller depends on rather than an internal detail.
    Note that it takes a header that has already been *joined*, as the gate's is;
    a caller holding the headers a request arrived with wants
    :func:`read_cookie_candidates`.
    """
    if not header:
        return []
    values: list[str] = []
    for segment in header.split(";"):
        key, separator, value = segment.partition("=")
        if not separator or key.strip() != name:
            continue
        candidate = value.strip()
        if len(candidate) >= 2 and candidate.startswith('"') and candidate.endswith('"'):
            candidate = candidate[1:-1]
        if candidate:
            values.append(candidate)
        if len(values) >= MAX_SESSION_COOKIE_CANDIDATES:
            break
    return values


def _read_bearer(header: str | None) -> str | None:
    """Return the token from an ``Authorization: Bearer <token>`` header.

    ``None`` for an absent header, a non-``Bearer`` scheme, or an empty token,
    so that a caller sending ``Authorization: Bearer`` with nothing after it is
    treated as carrying no credential rather than as offering an empty one.
    """
    if not header:
        return None
    scheme, separator, token = header.partition(" ")
    if not separator or scheme.strip().lower() != "bearer":
        return None
    return token.strip() or None


def _exchange_query_token(scope: Scope) -> str | None:
    """Return a ``?token=`` operator secret eligible to bootstrap a session.

    ``None`` unless the request is a **GET** to one of
    :data:`TOKEN_EXCHANGE_PATHS` carrying a non-empty ``token`` query parameter.
    Every one of those conditions is a security boundary, not a convenience:

    * **GET only.** A secret that reaches the server in a URL is written to
      access logs and browser history; permitting it on a mutating method would
      let a logged or shared URL replay a state change.
    * **Exchange paths only.** ``?token=`` is not a universal credential — it
      bootstraps the cookie on exactly the two login-landing pages and nowhere
      else.
    * **Never a websocket.** A websocket handshake synthesises a ``GET`` method,
      so the scope ``type`` is checked explicitly to keep a URL-borne secret from
      opening a live channel.

    A caller that clears these gates presents the token as its one credential,
    and the middleware judges it with a single :func:`WebCredentials.verify_operator`.
    """
    if scope.get("type") != "http":
        return None
    if (scope.get("method") or "").upper() != "GET":
        return None
    if (scope.get("path") or "") not in TOKEN_EXCHANGE_PATHS:
        return None
    raw = scope.get("query_string") or b""
    # ``latin-1`` cannot raise on the arbitrary bytes an unauthenticated query
    # string may hold; ``parse_qs`` drops blank values, so ``?token=`` with no
    # value yields no key and is correctly treated as carrying no credential.
    params = parse_qs(raw.decode("latin-1"))
    values = params.get("token")
    if not values:
        return None
    return values[0].strip() or None


def _body_has_url(body: bytes | None) -> bool:
    """Whether a JSON request body carries a top-level ``url`` key.

    ``True`` for anything that cannot be answered — an unreadable body, one that
    is not JSON, one that is not an object. This is the fail-closed direction
    that :func:`osprey.interfaces.web_auth.classify` documents: a body the gate
    cannot read must be treated as the URL-backed registration that only an
    operator may make, never as the harmless one.
    """
    if body is None:
        return True
    try:
        parsed = json.loads(body)
    except (ValueError, UnicodeDecodeError):
        return True
    return not isinstance(parsed, dict) or "url" in parsed


def _recovery_html() -> str:
    """The one sentence on the refusal page that says how to get back in.

    Which sentence is true depends on the shape, and the shape is readable from
    :data:`TERMINAL_USER_ENV` — set only by the multi-user deployment, which
    mounts one container per user behind nginx.

    * Set — the container's ``osprey web`` prints no ``Open:`` line at all: it
      suppresses the announcement whenever a bind host is declared, because
      nginx owns the way in. Telling the reader to re-open a line nothing
      printed is a dead end, and a browser genuinely does reach this page in
      that shape (``auth.method: none`` leaves the app's own gate as the
      outermost one). The way in there is ``osprey users login-url``.
    * Unset — single-user, where the launcher did print the line and re-opening
      it is exactly right.

    Both branches are fixed strings. The user name is not interpolated: it is
    not a credential, but the reader already has it in their own URL, and a
    static page is one less thing that can echo a request back at a browser.
    """
    if os.environ.get(TERMINAL_USER_ENV, "").strip():
        return (
            "<p>Ask whoever runs this deployment for a fresh login link, or run "
            "<code>osprey users login-url &lt;user&gt;</code> on the deployment "
            "host. Opening that link hands this browser a fresh session.</p>"
        )
    return (
        "<p>Re-open the login link the command that started this server printed — "
        "the line beginning <code>Open:</code>, whose URL carries a "
        "<code>?token=</code>. Opening it hands this browser a fresh session.</p>"
    )


def _refusal_page(status: int, detail: str) -> str:
    """Render the HTML a *navigating* browser gets instead of the JSON refusal.

    Deliberately one self-contained string with no asset references. The static
    mounts are unauthenticated and would load, but a refusal page that depends
    on them is a refusal page that renders blank the moment a mount is missing
    — and this page exists precisely for the operator whose session is already
    broken. Nothing here is dynamic except the status, the detail and which of
    :func:`_recovery_html`'s two fixed sentences applies; the first two are this
    module's own constants, and ``detail`` is escaped anyway, because a page
    that interpolates a value into markup should not depend on where the value
    came from staying true.
    """
    return (
        "<!DOCTYPE html>\n"
        # No script runs here, so the page-ready mark is in the markup.
        '<html lang="en" data-page-ready="true"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        "<title>OSPREY — sign in required</title><style>"
        "body{margin:0;min-height:100vh;display:flex;align-items:center;"
        "justify-content:center;background:#14161a;color:#e6e8eb;"
        "font:16px/1.6 ui-sans-serif,system-ui,-apple-system,sans-serif}"
        "main{max-width:34rem;padding:2rem}"
        "h1{font-size:1.35rem;margin:0 0 .75rem}"
        "p{margin:0 0 .75rem;color:#aab2bd}"
        "code{background:#1e2228;border-radius:4px;padding:.1rem .35rem;color:#e6e8eb}"
        "small{color:#6d7580}"
        "</style></head><body><main>"
        "<h1>This session is not signed in</h1>"
        "<p>OSPREY needs a browser session before it will serve this page.</p>"
        f"{_recovery_html()}"
        f"<p><small>{status} — {html.escape(detail)}</small></p>"
        "</main></body></html>\n"
    )


async def _peek_body(receive: Receive) -> tuple[bytes | None, Receive]:
    """Read the request body, returning it and a ``receive`` that replays it.

    An ASGI body can only be read once, so a gate that consumes it to make a
    decision has to give the application back a stream indistinguishable from
    the one it took. The replacement replays the buffered messages verbatim —
    including a ``http.disconnect`` that arrived mid-body — before delegating to
    the original callable, so a handler that streams, or that checks
    ``more_body``, sees exactly what it would have seen.

    Returns:
        ``(body, receive)`` where ``body`` is ``None`` when the request exceeded
        :data:`MAX_BODY_PEEK_BYTES` or ended early — the "unknowable" answer
        that :func:`_body_has_url` turns into the safe tier.
    """
    buffered: list[Message] = []
    size = 0
    truncated = False
    while True:
        message = await receive()
        buffered.append(message)
        if message.get("type") != "http.request":
            truncated = True
            break
        size += len(message.get("body") or b"")
        if size > MAX_BODY_PEEK_BYTES:
            truncated = True
            break
        if not message.get("more_body", False):
            break

    # A copy, not ``buffered`` itself: the join below reads that list, and a
    # replay that consumed it would leave the body it returned empty.
    pending = list(buffered)

    async def replay() -> Message:
        if pending:
            return pending.pop(0)
        return await receive()

    if truncated:
        return None, replay
    body = b"".join(message.get("body") or b"" for message in buffered)
    return body, replay


#: The ASGI wire spelling of the owner header — lower-cased, as a scope's
#: header names are. Derived from the one place that header is named rather
#: than retyped, so the minting site here cannot drift from the readers.
_OWNER_HEADER_WIRE = OWNER_HEADER.lower().encode("latin-1")

#: Where the gate records who an admitted connection belongs to. Read by an
#: in-process route as ``request.state.osprey_owner`` (Starlette's ``state``
#: property is backed by this same scope dict), so a relay that builds its own
#: forwarded headers can mint the owner from the credential the gate matched
#: instead of trusting anything inbound. Exported because that reader is the
#: contract: a relay spelling the key for itself agrees with the gate only
#: until one of them is renamed, after which every write it forwards is
#: owner-less and nothing says so.
OWNER_STATE_KEY = "osprey_owner"

#: Where the gate records that a request was admitted on the panel token and on
#: nothing stronger. Read downstream as ``scope["state"]`` — the dict behind
#: ``request.state`` — by the one route that answers differently for that
#: credential: the terminal proxy's hop to an opted-in sidecar's MCP transport,
#: which forwards a panel-token call and refuses an operator's. The value is
#: ``True`` and the key is otherwise absent.
#:
#: A watchdog judge's read token sets the same mark: it is an agent's
#: credential, admitted only on routes the panel token is also admitted on, so
#: the proxy forwards such a call exactly as it forwards the session agent's.
#:
#: Written in :meth:`WebAuthMiddleware._authenticate_panel` and nowhere else.
#: The gate also drops any value already on the scope before it looks at a
#: credential, so a request admitted any other way never carries one. Exported
#: for the same reason as :data:`OWNER_STATE_KEY`: reader and writer must share
#: one spelling.
PANEL_ADMISSION_STATE_KEY = "osprey_panel_token_admitted"


def admin_owner(
    request: Request, environ: Mapping[str, str], *, untouched: str, refused: str
) -> str:
    """The admin behind ``request``, or a 403 naming why there is none.

    The owner is the one :data:`OWNER_STATE_KEY` holds, read through
    :func:`~osprey.utils.owner_header.owner_from_header`. When
    ``OSPREY_SETTINGS_ADMINS`` is set, only a login it lists is admitted; when it
    is blank, every named owner is.

    Args:
        request: The admitted request.
        environ: The service's environment.
        untouched: What the request would have done, as in "nothing was read".
        refused: The 403 detail for an owner the admin list leaves out.

    Raises:
        HTTPException: 403 when the request names no owner, or names one that
            is not an admin.
    """
    # Deferred: the settings store pulls in the settings registry, which every
    # service that only needs the middleware would otherwise load.
    from osprey.settings_changes.store import ADMINS_ENV, admins_from
    from osprey.utils.owner_header import owner_from_header

    owner = owner_from_header(getattr(request.state, OWNER_STATE_KEY, None))
    if owner is None:
        raise HTTPException(
            status_code=403, detail=f"the terminal named no admin; nothing was {untouched}"
        )
    if environ.get(ADMINS_ENV, "").strip() and owner not in admins_from(environ):
        raise HTTPException(status_code=403, detail=refused)
    return owner


def _stamp_owner(scope: Scope, account: str | None) -> None:
    """Record who this admitted connection belongs to — or that it names nobody.

    Two edits to the scope, and the first is the one that carries the security
    property:

    * **every inbound ``X-Osprey-Owner`` is dropped, whatever ``account`` is.**
      That header decides who a queued plan is filed under and whose chip
      governs its writes, and the browser sending it sits inside a session the
      agent can drive, so an inbound value is a claim and never evidence. The
      gate is where the claim stops, unconditionally: at a shared sidecar's own
      address a login names nobody, and dropping only on the naming paths would
      leave exactly that door able to attribute a plan to a roster user.
    * **the minted value is appended only when the credential named an
      account.** A cookie, a ``?token=`` exchange, a panel token and the
      deployment-wide secret presented at a sidecar all authorise without
      naming a human; such a connection carries no owner header at all and
      leaves :data:`OWNER_STATE_KEY` unset, which is how a reader downstream
      tells "nobody" from a name it may trust. An empty ``account`` is not a
      name and is treated as nobody.

    ``latin-1`` for the same reason :func:`_scope_headers` decodes that way — it
    is the ASGI wire encoding — and ``replace`` because encoding must not be
    able to fail: an account name outside that range would otherwise turn a
    valid credential into a 500. Mangled, the value fails
    :func:`~osprey.utils.owner_header.owner_from_header` at the reader and the
    work is recorded owner-less, which is the one failure this path may have.

    The two halves of the stamp therefore disagree for an account outside
    ``latin-1``: :data:`OWNER_STATE_KEY` holds the credential's account
    verbatim while the header carries the ``replace``-mangled bytes, and two
    such accounts collapse to the same header value. The end state is the same
    either way — ``owner_from_header``'s allowlist refuses both the mangled
    bytes and the raw non-ASCII name, so the work is owner-less — so a relay
    minting its own forwarded header from the state key inherits a value it
    cannot attribute rather than one it might attribute wrongly.

    Called on ``http`` and ``websocket`` scopes alike — a terminal websocket
    carries keystrokes into a shell, so it is as much a write path as a POST —
    and on no other type, the gate having already passed those through.
    """
    state = scope.setdefault("state", {})
    if account:
        state[OWNER_STATE_KEY] = account
    else:
        state.pop(OWNER_STATE_KEY, None)

    headers = [
        (name, value)
        for name, value in (scope.get("headers") or ())
        if name.lower() != _OWNER_HEADER_WIRE
    ]
    if account:
        headers.append((_OWNER_HEADER_WIRE, account.encode("latin-1", "replace")))
    scope["headers"] = headers


class WebAuthMiddleware:
    """Pure-ASGI gate refusing every unauthenticated request to an interface app.

    OSPREY's interfaces run in the same process as the agent's sandbox and are
    reachable over loopback, so before this existed anything the agent spawned
    could drive the operator's terminal API — read the chat, rewrite the safety
    configuration, repoint a panel proxy. This middleware is the one place that
    stops it, which is why it is structural rather than a dependency each route
    declares: a route added without the dependency would be open, and "someone
    forgets" is not an acceptable failure mode for the only thing standing
    between a sandboxed process and the console.

    **Pure ASGI, not** :class:`~starlette.middleware.base.BaseHTTPMiddleware`.
    That base class dispatches ``http`` scopes only and passes everything else
    through untouched, so both terminal websockets — the ones that carry
    keystrokes into a shell — would complete their handshake behind a gate that
    believes it is refusing them.

    Three credentials are accepted, and **exactly one is checked per request**,
    chosen by which the caller presented rather than by which one verifies:

    * ``X-Osprey-Terminal-Secret`` → the operator secret. Full access.
    * the session cookie (:func:`session_cookie_name`) → a live browser session.
      Full access.
    * ``Authorization: Bearer`` → the panel token. Allowed only where
      :func:`osprey.interfaces.web_auth.classify` returns :data:`Tier.PANEL`.
      A bearer that is not the panel token may be a live watchdog judge's read
      token, allowed only where :func:`osprey.interfaces.web_auth.judge_admission`
      admits it.

    Ahead of all three sits the **token exchange**: a ``?token=`` on a **GET**
    to a :data:`TOKEN_EXCHANGE_PATHS` page carries the operator secret,
    presented once by a cookie-less browser following the login URL. The gate
    answers it itself — ``303`` to the token-stripped URL with a session cookie
    attached — rather than admitting it to a handler. Doing it here is what
    makes the login URL work on *every* interface that installs this gate
    instead of only the one that remembered to write an exchange route, and it
    means the secret leaves the address bar on the first response, before the
    page renders and before any subresource can carry it in a ``Referer``.
    Scoped tightly (GET + exchange paths only) because a secret in a URL leaks,
    so it can never authenticate a mutating request or an arbitrary route.

    **The Origin check applies to every credential, not only the cookie.** It
    was once scoped to the cookie path on the reasoning that no browser sends
    the operator header — which is false in the multi-user shape, where nginx
    injects that header on every authenticated browser request, so scoping the
    check to cookies switched app-level CSRF off for exactly the deployment that
    has real users. A request that carries an ``Origin`` at all is a browser
    request whatever else it carries, so a present-and-foreign ``Origin`` on a
    mutating or websocket request is refused regardless of credential.
    Non-browser callers (a probe, a script, an in-process companion) send no
    ``Origin`` and are unaffected; the cookie path additionally refuses an
    *absent* ``Origin`` that no ``Sec-Fetch-Site: same-origin`` vouches for,
    because a cookie is the one credential a browser attaches to a request the
    operator did not intend to make.

    Checking only the presented credential is what keeps the cost of a request
    at one :func:`secrets.compare_digest` and no I/O. It also means a caller
    that sends a *wrong* operator header is refused rather than falling through
    to its cookie — deliberate: falling through would make the number of
    comparisons, and so the time, depend on how many credentials were wrong.

    **Every admitted connection is stamped with its owner** by
    :func:`_stamp_owner`, from the credential that matched and never from an
    inbound header. Only the operator secret can name anyone, and only in a
    shape where the process knows which human holds it; the cookie, the
    ``?token=`` exchange and the panel token admit without naming, and the
    stamp says so by leaving the connection owner-less. The inbound header is
    dropped either way, the exempt paths included: they authenticate nobody, so
    they name nobody, and they are stamped all the same — which is the
    guarantee that holds however the exempt set is widened, since an exempt
    route then reads nobody rather than a claim. That is what makes this gate,
    with the terminal proxy, a trust boundary for attribution rather than a
    relay of claims.

    Refusals are shaped per protocol: HTTP answers ``401``/``403`` with a JSON
    ``{"detail": ...}`` — or, when the caller's ``Accept`` asks for HTML (a
    browser *navigating*, rather than a script fetching), a small HTML page
    saying the same thing, so a single-user operator whose session expired lands
    on a readable explanation instead of raw JSON. A websocket is refused **at
    the handshake** with the JSON status and body through the
    ``websocket.http.response`` ASGI extension, so the client sees an HTTP error
    it can read instead of a socket that opens and immediately closes.
    """

    def __init__(
        self,
        app: ASGIApp,
        *,
        cookie_name: str | None = None,
        external_origin: str | None = None,
    ) -> None:
        """Wrap ``app``.

        Args:
            app: The next ASGI application in the stack.
            cookie_name: The browser session cookie's name — both the one the
                gate looks for and the one the token exchange sets. Defaults to
                deriving it per request from :data:`WEB_PORT_ENV`, because an
                app is often constructed before the port it will be served on
                has settled; pass a value to pin it (a companion app that must
                accept the hub's cookie, or a test).
            external_origin: The origin browsers reach this app at. Defaults to
                reading :data:`EXTERNAL_ORIGIN_ENV` per request, falling back to
                the request's own ``Host``.
        """
        self.app = app
        self._cookie_name = cookie_name
        self._external_origin = external_origin

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        """Authenticate one connection, answer its token exchange, or refuse it."""
        if scope["type"] not in ("http", "websocket"):
            await self.app(scope, receive, send)
            return

        # Nothing upstream of the gate may vouch for a panel-token admission:
        # the mark exists only once ``_authenticate_panel`` has set it.
        inbound_state = scope.get("state")
        if inbound_state:
            inbound_state.pop(PANEL_ADMISSION_STATE_KEY, None)

        path = scope.get("path") or ""
        # A hub-local C-ASSETS path under /panel/<id>/ is exempt for a plain
        # GET/HEAD only: those are the methods its local route answers, and
        # anything else on the same path (or a websocket) is matched by the
        # proxy's catch-all instead, which must stay behind the gate.
        exempt = (
            is_exempt_path(path)
            or (
                scope["type"] == "http"
                and scope.get("method") in _ASSET_METHODS
                and is_panel_asset_path(path)
            )
            # A C-CAP path carries its own credential, which the route under
            # it validates; the cookie and the Origin check do not apply.
            or is_panel_cap_path(path)
        )

        # Read before the exempt short-circuit, because one exchange page
        # (``/static/session.html``) is itself exempt: a browser with no cookie
        # has to be able to reach it, and it is also where a login URL may point.
        # Skipping the token there would leave the secret in the address bar of
        # the very page whose job is to trade it for a cookie.
        query_token = _exchange_query_token(scope)
        if exempt and query_token is None:
            # An exempt route authenticates nobody, so it names nobody — but the
            # inbound claim still has to die here, because "which routes are
            # exempt" and "which routes read an owner" are two lists nothing
            # keeps in step. Stamping unconditionally means the gate drops the
            # header on every path it passes, exempt or not, and widening the
            # exempt set can never open an attribution hole.
            _stamp_owner(scope, None)
            await self.app(scope, receive, send)
            return

        headers = _scope_headers(scope)
        try:
            credentials = get_web_credentials(scope.get("app"))
        except RuntimeError:
            # The container shape declared a bind host but supplied no operator
            # secret, so the holder cannot populate and re-raises on every call.
            # This already fails closed — the raise is before any downstream
            # call — but letting it surface as an unhandled ASGI 500 makes the
            # one refusal that means "this gate is not operational" the one
            # refusal shaped like a crash. A 503 says it plainly, and matches
            # the auth sidecar's unconfigured answer.
            if exempt:
                # An exempt page needs no credential, so an unpopulatable holder
                # must not take it down; the exchange simply does not happen and
                # the page renders as it would have with no token at all. The
                # stamp needs no credential either, so the inbound claim dies
                # here too.
                _stamp_owner(scope, None)
                await self.app(scope, receive, send)
                return
            logger.error(
                "web credentials are unavailable; refusing all authentication "
                "(the deployment declared a bind host but supplied no operator secret)",
            )
            await self._refuse(scope, send, 503, _UNAVAILABLE_DETAIL, headers)
            return

        # A cookie-less browser following a login URL presents the operator
        # secret as ``?token=`` on a GET to an exchange path. It is judged on
        # that token alone — refused if wrong rather than falling through to
        # another credential, the same deny-path discipline the header secret
        # below follows — and, when valid, answered here with the session cookie
        # and a redirect that drops the token. This runs BEFORE the credential
        # ladder so a valid login URL always gets the secret out of the address
        # bar, even on a request that some other credential would also have
        # admitted. Scoped to GET + exchange paths by :func:`_exchange_query_token`,
        # so a URL-borne secret can never authenticate a mutating request or an
        # arbitrary route.
        if query_token is not None:
            if credentials.verify_operator(query_token):
                # A login URL names nobody: it is the deployment's secret in an
                # address bar, and the session it mints is anonymous for the
                # whole of its life. Stamped all the same, so the inbound
                # header is dropped on the one request that reaches a page.
                _stamp_owner(scope, None)
                await self._exchange(scope, send, credentials, headers)
            elif exempt:
                # No credential is needed here anyway: decline the exchange and
                # let the page render, rather than inventing a refusal for a
                # route that is open by design. A declined exchange names
                # nobody, and the stamp drops the inbound claim as on every
                # other passed-through path.
                _stamp_owner(scope, None)
                await self.app(scope, receive, send)
            else:
                await self._refuse(scope, send, 401, _INVALID_DETAIL, headers)
            return

        secret = (headers.get(OPERATOR_SECRET_HEADER) or "").strip()
        if secret:
            # The same one compare-all loop ``verify_operator`` wraps, asked for
            # the answer it throws away: which operator this is. Three answers,
            # and the last two must not be confused — a secret that authorises
            # without naming a human admits the caller and attributes nothing.
            identity = credentials.identify_operator(secret)
            if identity is None:
                await self._refuse(scope, send, 401, _INVALID_DETAIL, headers)
                return
            if self._origin_refused(scope, headers, strict=False):
                await self._refuse(scope, send, 403, _ORIGIN_DETAIL, headers)
                return
            _stamp_owner(scope, identity if isinstance(identity, str) else None)
            await self._admit(scope, receive, send, headers)
            return

        cookie_name = self._cookie_name or session_cookie_name()
        session_ids = read_cookies(headers.get("cookie"), cookie_name)
        if session_ids:
            await self._authenticate_session(
                scope, receive, send, credentials, headers, session_ids
            )
            return

        token = _read_bearer(headers.get("authorization"))
        if token is not None:
            await self._authenticate_panel(scope, receive, send, credentials, headers, token)
            return

        await self._refuse(scope, send, 401, _MISSING_DETAIL, headers)

    async def _authenticate_session(
        self,
        scope: Scope,
        receive: Receive,
        send: Send,
        credentials: WebCredentials,
        headers: dict[str, str],
        session_ids: list[str],
    ) -> None:
        """Admit a cookie-bearing request, subject to the strict Origin check.

        ``session_ids`` is every value the ``Cookie`` header carried under the
        session name, bounded by :data:`MAX_SESSION_COOKIE_CANDIDATES`; any one
        of them being live admits the request, so a shadowing cookie set by a
        sibling host cannot lock the operator out. The check is *strict* here —
        an absent ``Origin`` still has to be vouched for by ``Sec-Fetch-Site`` —
        because the cookie is the credential a browser attaches on its own.
        """
        if not any(credentials.verify_session(session_id) for session_id in session_ids):
            await self._refuse(scope, send, 401, _INVALID_DETAIL, headers)
            return
        if self._origin_refused(scope, headers, strict=True):
            await self._refuse(scope, send, 403, _ORIGIN_DETAIL, headers)
            return
        # A session id names no account: nothing about the login that minted it
        # was attributable, and inferring an owner from the browser's own header
        # is exactly the claim this gate exists to drop.
        _stamp_owner(scope, None)
        await self._admit(scope, receive, send, headers)

    async def _authenticate_panel(
        self,
        scope: Scope,
        receive: Receive,
        send: Send,
        credentials: WebCredentials,
        headers: dict[str, str],
        token: str,
    ) -> None:
        """Admit a panel-token or judge-token request, but only to a route its credential opens.

        A bearer that is not the panel token may be a watchdog judge's read
        token (:class:`~osprey.interfaces.web_auth.JudgeGrants`); it is judged by
        :func:`~osprey.interfaces.web_auth.judge_admission` alone: admitted on a
        granted application's safe-method agent route, ``403`` anywhere else
        while it is live, ``401`` once revoked.

        No websocket is ever panel-tier, and that is enforced here rather than
        left to the route table. A websocket carries a live channel — the
        terminal's sockets carry keystrokes into a shell — so the panel token,
        which exists for the narrow set of arrangement calls an in-process
        companion makes and for the terminal proxy's HTTP hops to the event
        dispatcher's MCP transport and to an opted-in sidecar's, must never
        open one. Deciding this structurally means a
        future ``("GET", "/api/...")`` panel-tier route cannot accidentally
        become reachable over a websocket handshake that synthesises ``GET``.
        """
        # The grants of the judge run this bearer belongs to; ``None`` for the panel token.
        judge: JudgeGrants | None = None
        if not credentials.verify_panel(token):
            judge = judge_grants_of(scope.get("app"))
            if judge is None or judge.panels_of(token) is None:
                await self._refuse(scope, send, 401, _INVALID_DETAIL, headers)
                return

        if scope["type"] == "websocket":
            if judge is not None:
                await self._refuse(scope, send, 403, _JUDGE_ROUTE_DETAIL, headers)
            else:
                await self._refuse(scope, send, 401, _TIER_DETAIL, headers)
            return

        if self._origin_refused(scope, headers, strict=False):
            await self._refuse(scope, send, 403, _ORIGIN_DETAIL, headers)
            return

        method = scope.get("method") or ""
        path = scope.get("path") or ""

        body_has_url = True
        if (method.upper(), path) == ("POST", "/api/panels/register"):
            body, receive = await _peek_body(receive)
            body_has_url = _body_has_url(body)

        panels = panel_registry_of(scope.get("app"))
        if judge is not None:
            verdict = judge_admission(judge, token, method, path, panels=panels)
            if verdict is JudgeAdmission.UNKNOWN:
                await self._refuse(scope, send, 401, _INVALID_DETAIL, headers)
                return
            if verdict is not JudgeAdmission.ADMITTED:
                await self._refuse(scope, send, 403, _JUDGE_ROUTE_DETAIL, headers)
                return
        elif classify(method, path, body_has_url, panels=panels) is not Tier.PANEL:
            await self._refuse(scope, send, 401, _TIER_DETAIL, headers)
            return
        # The panel token is one shared value held by every in-process
        # companion, so it identifies a component and never a person.
        _stamp_owner(scope, None)
        # The one place this mark is set. A route that must tell this
        # credential from an operator's reads it; see the constant.
        scope.setdefault("state", {})[PANEL_ADMISSION_STATE_KEY] = True
        await self._admit(scope, receive, send, headers)

    async def _admit(
        self, scope: Scope, receive: Receive, send: Send, headers: dict[str, str]
    ) -> None:
        """Hand an authenticated request on, unless its body is one a form could send.

        Every credential converges here once it is accepted, so the body-type
        rule applies to all of them alike, as the Origin check does.
        """
        if self._body_type_refused(scope, headers):
            await self._refuse(scope, send, 415, _BODY_TYPE_DETAIL, headers)
            return
        await self.app(scope, receive, send)

    @staticmethod
    def _body_type_refused(scope: Scope, headers: dict[str, str]) -> bool:
        """Whether this write carries a body type an HTML form can send.

        Applies to an ``http`` request with an unsafe method, outside the
        proxied ``/panel/`` tree. A request with no ``Content-Type`` passes —
        a form always declares one, and the routes that read no body are posted
        bodiless — as does every JSON type and anything else a form cannot
        produce (the chat attachment upload's ``application/octet-stream``).
        A route in :data:`FORM_BODY_ROUTES` takes a form type with a non-blank
        :data:`FORM_UPLOAD_HEADER`.

        Answered ``415`` and not filed in the audit ledger: like a ``413`` it is
        about the request's shape, not about who sent it.
        """
        if scope["type"] != "http":
            return False
        method = (scope.get("method") or "").upper()
        if method in SAFE_METHODS:
            return False
        path = scope.get("path") or ""
        if path.startswith(_PROXIED_PANEL_PREFIX):
            return False
        media_type = headers.get("content-type", "").split(";", 1)[0].strip().lower()
        if media_type not in FORM_BODY_TYPES:
            return False
        if (method, path) in FORM_BODY_ROUTES:
            return not headers.get(FORM_UPLOAD_HEADER.lower(), "").strip()
        return True

    def _origin_refused(self, scope: Scope, headers: dict[str, str], *, strict: bool) -> bool:
        """Whether this request must be refused for its ``Origin``.

        Called from :meth:`__call__` for every credential rather than from the
        cookie path alone. ``strict`` is the one thing that differs between
        them:

        * ``strict=False`` (operator header, panel token) — an ``Origin`` that
          is present and foreign is refused; an absent one is not. Those two
          credentials are also sent by non-browser callers, which send no
          ``Origin`` at all, so demanding one would refuse every script and
          probe. In the multi-user shape the operator header arrives on genuine
          browser requests too — nginx injects it — and those *do* carry an
          ``Origin``, which is exactly the case this catches.
        * ``strict=True`` (session cookie) — an absent ``Origin`` must still be
          vouched for by ``Sec-Fetch-Site: same-origin``, because the cookie is
          attached by the browser whether or not the operator meant to send it.
        """
        if not self._origin_check_applies(scope):
            return False
        if "origin" not in headers and not strict:
            return False
        if self._origin_matches(scope, headers):
            return False
        self._log_origin_refusal(scope, headers)
        return True

    def _log_origin_refusal(self, scope: Scope, headers: dict[str, str]) -> None:
        """Say, once, which two origins disagreed and on what request.

        This is the only refusal whose cause lives in deployment configuration
        rather than in what the caller sent, and without a line here it is
        indistinguishable from a working deployment: the page loads (safe
        methods are exempt from the check), every write is refused, and the
        JSON detail says only that the request was cross-origin. Neither origin
        is a credential and neither is echoed to the browser, so both can be
        named. No rate limiting: this fires only on requests already refused.
        The line names the one-origin limit and links where it is documented.
        """
        origin = headers.get("origin")
        received = (
            repr(origin)
            if origin is not None
            else f"absent (Sec-Fetch-Site: {headers.get('sec-fetch-site') or 'absent'})"
        )
        method = WEBSOCKET_METHOD if scope["type"] == "websocket" else (scope.get("method") or "?")
        logger.warning(
            "Refusing %s %s: Origin %s does not match this app's own origin %r. "
            "This deployment accepts writes from one origin only, so every browser "
            "has to reach it on that address. If the two differ only in how this "
            "deployment is addressed, %s is what the app was told to expect. See %s",
            method,
            scope.get("path") or "?",
            received,
            self._resolve_external_origin(scope, headers),
            EXTERNAL_ORIGIN_ENV,
            PERIMETER_LIMITS_URL,
        )

    def _origin_check_applies(self, scope: Scope) -> bool:
        """Whether this request is of a shape whose Origin needs checking.

        Websockets always, because a websocket handshake is a cross-site request
        a page can make with the operator's cookie attached and then talk
        through. Otherwise only the unsafe methods: a cross-site ``GET`` cannot
        be read back by the page that made it.
        """
        if scope["type"] == "websocket":
            return True
        return (scope.get("method") or "").upper() not in SAFE_METHODS

    def _origin_matches(self, scope: Scope, headers: dict[str, str]) -> bool:
        """Whether the request's Origin is this app's own.

        The comparison is whole-string, case-insensitive, and made after both
        sides are put in the browser's own serialization by
        :func:`_normalize_origin` — an origin's scheme and host are
        case-insensitive, and a scheme's default port is not part of how a
        browser writes one. Nothing else about it may differ. Never a prefix
        match: ``https://osprey.example.com.attacker.test`` starts with the real
        origin.

        With no ``Origin`` header the decision falls to ``Sec-Fetch-Site``,
        where only ``same-origin`` passes. When neither header is present the
        answer is no: a browser sends one or both on every request this check
        applies to, so their joint absence means the cookie is being replayed by
        something that is not the browser it was issued to.
        """
        expected = self._resolve_external_origin(scope, headers)
        origin = headers.get("origin")
        if origin is None:
            return headers.get("sec-fetch-site", "").strip().lower() == "same-origin"
        return bool(expected.strip()) and _normalize_origin(origin) == _normalize_origin(expected)

    def _resolve_external_origin(self, scope: Scope, headers: dict[str, str]) -> str:
        """The origin a browser reaches this app at.

        :data:`EXTERNAL_ORIGIN_ENV` wins where it is set, which is the reverse
        proxy shape: nginx terminates ``https://host/u/<user>`` and forwards to
        a container whose own ``Host`` is a service name no browser has ever
        seen, so deriving the origin there would refuse every real request.

        Otherwise it is derived from the request's own ``Host`` — correct for
        the single-user shape, where the browser and the app agree about the
        address because there is nothing in between. Deriving it per request
        rather than pinning one at startup is what lets the same process answer
        on ``localhost`` and ``127.0.0.1`` without being told both.

        An empty answer (no configured origin, no ``Host``) refuses every
        request carrying an ``Origin``, which is the fail-closed direction.
        """
        configured = self._external_origin
        if configured is None:
            configured = os.environ.get(EXTERNAL_ORIGIN_ENV, "")
        configured = configured.strip()
        if configured:
            return configured
        host = headers.get("host", "").strip()
        if not host:
            return ""
        scheme = scope.get("scheme") or "http"
        return f"{_ORIGIN_SCHEME.get(scheme, scheme)}://{host}"

    async def _exchange(
        self,
        scope: Scope,
        send: Send,
        credentials: WebCredentials,
        headers: dict[str, str],
    ) -> None:
        """Trade a verified ``?token=`` for a session cookie and redirect.

        Answered by the gate itself, not passed downstream: the exchange is the
        same on every interface, and a handler-level implementation is one each
        app has to remember to write. Six properties are load-bearing:

        * **303, not 302.** The exchange is a GET, and 303 states plainly that
          the follow-up is a GET too.
        * **The token is dropped from the redirect target**, and only the token
          — a sibling query parameter the login URL carried survives, so a
          deep link still lands where it meant to. The secret leaves the address
          bar, browser history and every later ``Referer`` on this first
          response, before the page renders and before it can fetch a
          subresource.
        * **The multi-user prefix is put back on.** nginx strips ``/u/<user>``
          before proxying, so the path this app sees is bare and a relative
          ``Location`` built from it would send the browser to the front door's
          root. See :func:`compute_url_prefix`.
        * **``HttpOnly``, ``SameSite=Lax``, ``Path=/``** (``<prefix>/`` under
          an explicit prefix, :func:`session_cookie_path`). ``Lax`` rather than
          ``Strict`` because the login link is a top-level cross-site
          navigation and ``Strict`` would withhold the cookie that was just
          set; the Origin check, not ``SameSite``, is what refuses forged
          cross-site requests.
        * **``Secure`` is derived, never assumed.** See :meth:`_cookie_is_secure`.
        * **``Max-Age`` is the configured session lifetime**, which makes the
          cookie persistent rather than a browser-session cookie that dies with
          the window: it survives a browser restart, and an operator who closes
          the control-room browser is not logged out by that alone. Stating the
          same number the server holds keeps the two expiries from disagreeing —
          a longer cookie would be presented after the server had already
          forgotten the session, a shorter one would drop a session still good.
          The browser's copy is a convenience, not the authority: the server
          refuses the session after its own deadline either way.
        """
        session_id = credentials.create_session()
        cookie = self._session_cookie(scope, headers, session_id, credentials.session_ttl_seconds)
        location = self._exchange_location(scope)
        await send(
            {
                "type": "http.response.start",
                "status": 303,
                "headers": [
                    (b"location", location.encode("latin-1")),
                    (b"content-length", b"0"),
                    (b"set-cookie", cookie.encode("latin-1")),
                ],
            }
        )
        await send({"type": "http.response.body", "body": b""})

    def _exchange_location(self, scope: Scope) -> str:
        """The token-stripped, prefix-restored URL the exchange redirects to."""
        path = scope.get("path") or "/"
        raw = (scope.get("query_string") or b"").decode("latin-1")
        # ``keep_blank_values`` so ``?theme=`` survives as itself rather than
        # vanishing; every ``token`` key is dropped, including a duplicate.
        remaining = [
            (key, value) for key, value in parse_qsl(raw, keep_blank_values=True) if key != "token"
        ]
        location = apply_url_prefix(compute_url_prefix(), path)
        if remaining:
            location = f"{location}?{urlencode(remaining)}"
        return location

    def _session_cookie(
        self, scope: Scope, headers: dict[str, str], session_id: str, max_age: int
    ) -> str:
        """Render the ``Set-Cookie`` value the exchange hands the browser.

        ``max_age`` is the session lifetime in seconds the server will honour,
        written out as ``Max-Age`` so the browser expires the cookie on the same
        schedule the server expires the session.
        """
        name = self._cookie_name or session_cookie_name()
        attributes = [
            f"{name}={session_id}",
            f"Path={session_cookie_path()}",
            "HttpOnly",
            "SameSite=Lax",
            f"Max-Age={max_age}",
        ]
        if self._cookie_is_secure(scope, headers):
            attributes.append("Secure")
        return "; ".join(attributes)

    def _cookie_is_secure(self, scope: Scope, headers: dict[str, str]) -> bool:
        """Whether the session cookie may be marked ``Secure``.

        Derived from the origin the *browser* reaches this app at — the same
        answer :meth:`_resolve_external_origin` gives the Origin check — rather
        than hard-coded either way, because both hard-codings are wrong for one
        of the two shapes. Always setting it would make the browser refuse the
        cookie over the single-user loopback ``http://`` origin, breaking the
        exchange the instant it is set; never setting it leaves a real
        deployment's session cookie eligible to be sent over plain HTTP, which
        is the one thing ``Secure`` exists to prevent.

        In the multi-user shape nginx terminates TLS and forwards over plain
        HTTP, so ``scope["scheme"]`` says ``http`` and only
        :data:`EXTERNAL_ORIGIN_ENV` knows the truth — which is exactly what
        :meth:`_resolve_external_origin` consults first.
        """
        return self._resolve_external_origin(scope, headers).strip().lower().startswith("https://")

    def _audit_refusal(
        self, scope: Scope, status: int, detail: str, headers: dict[str, str]
    ) -> None:
        """File one ``401``/``403`` in the unified ledger.

        The record's *actor* is this container's own audit identity, filled in
        by the writer from :func:`~osprey_connectors.identity.acting_identity` (this
        layer names none) — never the forwarded account. The two are different
        questions: the actor says which deployment identity's ledger this
        belongs in (and which file it can be written to), while the account is
        a claim that arrived on the request and is recorded as such, inside
        ``detail`` — with the provider's subject beside it as ``oidc_subject=``
        only where it differs. Letting a header choose the actor would let a
        caller file records under somebody else's name.

        ``session`` is ``None`` and stays that way: no audit session id exists
        for a request that never reached a session, and inventing one would
        join this record to a session that never existed.

        Every line of this — the status filter, the header decode, the detail
        assembly — runs inside :func:`_emit_audit_record`'s never-raises
        boundary, because a refusal this method could not describe must still
        be a refusal the caller receives.
        """

        def build() -> dict[str, Any] | None:
            if status not in AUDITED_REFUSAL_STATUSES:
                return None
            record_detail, role = _audit_detail(scope, headers)
            return {
                "surface": WEB_AUTH_SURFACE,
                "posture": WEB_AUTH_POSTURE,
                "posture_source": POSTURE_SOURCE_APP,
                "session": None,
                "subject": _audit_subject(scope),
                "decision": DECISION_REFUSED,
                "reason": REFUSAL_REASONS.get(detail, REASON_UNCATEGORIZED),
                "detail": record_detail or None,
                "role": role,
            }

        _emit_audit_record(build)

    async def _refuse(
        self,
        scope: Scope,
        send: Send,
        status: int,
        detail: str,
        headers: dict[str, str] | None = None,
    ) -> None:
        """Answer one refused connection, in the shape its protocol expects.

        A websocket is refused with a real HTTP response where the server offers
        the ``websocket.http.response`` extension — uvicorn's does — because a
        client that is told ``401`` can report an expired session, while one
        that is told only "closed" cannot tell that from a crash. The
        :data:`WEBSOCKET_REFUSAL_CODE` close is the fallback for a server that
        does not advertise the extension, and it never accepts the handshake
        first: an accepted socket is a socket that briefly existed.

        An HTTP refusal is JSON unless the caller's ``Accept`` asks for HTML,
        which distinguishes a browser *navigating* to a page from a script
        fetching data. That distinction is what stops a single-user operator
        whose session expired from being shown raw JSON: there is no perimeter
        in that shape to redirect them to a login page, so this gate is the only
        thing that can explain what happened. The status is identical either
        way, and so is the meaning — only the rendering differs, and no
        machine-readable client sees the change (``fetch``/``XHR`` default to
        ``Accept: */*``).

        **Every refusal is filed here**, before the answer is written, because
        this is the one place all of them converge: eight call sites across the
        credential ladder, the token exchange and the tier check reach it, and
        an emitter at any of them would be one somebody forgets to add to the
        ninth. Only :data:`AUDITED_REFUSAL_STATUSES` are filed — a ``503`` is
        the gate reporting its own unavailability, not a decision about this
        caller.
        """
        self._audit_refusal(scope, status, detail, headers or {})
        wants_html = (
            scope["type"] == "http" and "text/html" in (headers or {}).get("accept", "").lower()
        )
        if wants_html:
            payload = _refusal_page(status, detail).encode("utf-8")
            content_type = b"text/html; charset=utf-8"
        else:
            payload = json.dumps({"detail": detail}).encode("utf-8")
            content_type = b"application/json"
        response_headers = [
            (b"content-type", content_type),
            (b"content-length", str(len(payload)).encode("ascii")),
        ]
        if scope["type"] == "websocket":
            extensions = scope.get("extensions") or {}
            if "websocket.http.response" in extensions:
                await send(
                    {
                        "type": "websocket.http.response.start",
                        "status": status,
                        "headers": response_headers,
                    }
                )
                await send({"type": "websocket.http.response.body", "body": payload})
            else:
                await send({"type": "websocket.close", "code": WEBSOCKET_REFUSAL_CODE})
            return
        await send({"type": "http.response.start", "status": status, "headers": response_headers})
        await send({"type": "http.response.body", "body": payload})


class HttpAuditMiddleware:
    """Pure-ASGI layer recording every state-changing request that got through.

    :class:`WebAuthMiddleware` records what the gate turned away. This records
    the other half — what it let in — and it is the half an operator actually
    reconstructs an incident from: a refused request changed nothing, while an
    admitted ``POST /api/config`` changed the safety configuration of a running
    terminal and leaves no other trace that it was this account which did it.

    **Innermost, by installation order.** ``configure_interface_app`` adds this
    first, which makes it the last layer before the router. Two consequences,
    both wanted: it never sees a request the gate refused (so a refusal is
    recorded once, by the gate, and never twice), and the status it records is
    the one the route actually produced rather than one a later layer rewrote.

    **The discriminator is** :data:`SAFE_METHODS`, and nothing else. Method is
    the one property of a request that is knowable before the route is chosen
    and that says whether state can change; a path allowlist would need an
    entry per interface and would be wrong the day a route was added. ``GET``,
    ``HEAD`` and ``OPTIONS`` pass through with no wrapper at all, which matters
    because they are the whole static-asset path.

    **Landing in every interface app is the point.** The terminal, ARIEL,
    channel finder, health and artifacts all call
    ``configure_interface_app``, so a mutation route added to any of them is
    audited the day it is written, without its author knowing this exists.

    What it deliberately does not do is decide anything: it never refuses, and
    it never inspects a body. It is an observer with a byte of state.
    """

    def __init__(self, app: ASGIApp) -> None:
        """Wrap ``app``.

        Args:
            app: The next ASGI application in the stack — in practice the
                router, since this layer is installed innermost.
        """
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        """Pass one connection through, recording it if it can change state.

        A safe method, a websocket and a lifespan message are handed straight
        on: not wrapping them is what keeps this layer off the hot path that
        serves every CSS file.

        The record is written in a ``finally``, so a route that raises before
        answering is still recorded — it was admitted, it ran, and whether it
        finished is exactly what the ledger should be able to say. The
        exception itself is not swallowed; ``ExceptionLoggingMiddleware`` sits
        outside this layer and still turns it into the 500 it always did.

        The mutation runs inside one :func:`~osprey.audit.dedup.decision_scope`,
        and the marker is read *inside* it — in the same ``finally``, which sits
        within the ``with`` block for exactly that reason. The scope resets the
        marker on the way out, so a read one line later would always see
        ``None`` and this layer would record over every inner decision. See
        :meth:`_record` for what it does with the answer.
        """
        if scope.get("type") != "http" or (scope.get("method") or "").upper() in SAFE_METHODS:
            await self.app(scope, receive, send)
            return

        # Imported here, not at module scope, for the reason `_emit_audit_record`
        # gives: `osprey.audit.dedup` pulls the writer in with it, and this module
        # sits in the import closure of every interface app and of the auth
        # sidecar. A `sys.modules` hit per mutation, and none at all for the safe
        # methods that returned above.
        from osprey.audit.dedup import decision_scope, recorded_decision

        status: list[int] = []

        async def audited_send(message: Message) -> None:
            if message["type"] == "http.response.start":
                status.append(message["status"])
            await send(message)

        with decision_scope():
            try:
                await self.app(scope, receive, audited_send)
            finally:
                self._record(
                    scope,
                    status[0] if status else None,
                    inner=recorded_decision(),
                )

    def _record(
        self, scope: Scope, status: int | None, *, inner: "RecordedDecision | None" = None
    ) -> None:
        """File one admitted mutation, under the decision the response implies.

        A ``4xx``/``5xx`` is recorded as a refusal with
        :data:`REASON_ROUTE_REFUSED`, not as an admission: the gate admitted
        the request but something inside declined it, and a layer that stamped
        everything it admitted ``allowed`` would overwrite the inner decision
        with a less true one. That is the same invariant
        :mod:`osprey.audit.dedup` generalises to the cases a status cannot
        show — a guard that refuses *and* returns a successful response — via
        a marker the inner recorder sets and the outer layer defers to.

        **The pairing is wired, not merely described.** *inner* is the marker
        an inner recorder left, read by :meth:`__call__` inside the scope it
        opened. When it is set, this layer files nothing: the route decided,
        and its record is the truer one. No route in any interface app writes
        to the unified ledger *today* — so *inner* is always ``None`` on the
        running path — but the mechanism is live rather than a recipe, because
        the recipe's one plausible misreading (read the marker after the scope
        closes) yields two records, the second of them ``allowed`` on a refused
        request, and nothing would have failed to say so.

        **An inner recorder must be on the task this layer awaits.** The
        marker is a ``ContextVar``, and Starlette runs a request's middleware
        chain and an ``async def`` route in one task, so a mark set there
        carries back to here. A ``def`` route does not qualify: Starlette runs
        it through ``run_in_threadpool``, which *copies* the context, and the
        mark dies with the worker thread — this layer then sees ``None`` and
        records over the route's decision. A sync route (and any recorder
        behind ``asyncio.create_task`` or ``to_thread``) must become
        ``async def``, or record through a seam outside this layer, before it
        can be an inner recorder. Note that several protected-write refusal
        helpers are sync functions; that is fine as long as every route calling
        them is ``async def``, since a sync helper called inline stays on the
        awaiting task.

        **The marker is not re-asserted outward.** ``configure_interface_app``
        installs this layer innermost, so nothing wraps it that could defer to
        it. The MCP middleware, which *can* be wrapped, does re-assert.

        A marker whose record did not land (``stored=False``) is still deferred
        to on a ``2xx``: this layer's own record would say ``allowed``, and
        ``allowed`` over a refusal is the outcome the marker exists to prevent.
        On a ``4xx``/``5xx`` it is not, because this layer's record says
        ``refused`` too — filing it turns a silence back into a duplicate-free
        single line.

        A missing status means the route raised before answering. It is
        recorded as an admission — the request was let in and ran — under
        :data:`REASON_MUTATION_UNANSWERED`, with ``status=none`` in ``detail``
        saying the same thing a second way. It is not guessed into a refusal
        the route never made, and it does not share a reason with the requests
        that succeeded.

        The whole body runs inside :func:`_emit_audit_record`'s never-raises
        boundary. That matters more here than on the gate: this method is
        called from a ``finally``, so a raise would both mask the route's own
        exception and turn a response the client has already received into a
        ``500``.
        """
        refused = status is not None and status >= 400
        if inner is not None and (inner.stored or not refused):
            # Deliberately plain ``scope`` lookups and lazy %-formatting: this
            # branch runs outside `_emit_audit_record`'s never-raises boundary,
            # from a `finally`, where anything that raised would mask the
            # route's own exception.
            logger.debug(
                "Deferring the audit record for %s %s to the route (%s/%s)",
                scope.get("method"),
                scope.get("path"),
                inner.decision,
                inner.reason,
            )
            return

        def build() -> dict[str, Any]:
            record_detail, role = _audit_detail(
                scope,
                _scope_headers(scope),
                status=str(status) if status is not None else _STATUS_NONE,
            )
            if refused:
                reason = REASON_ROUTE_REFUSED
            elif status is None:
                reason = REASON_MUTATION_UNANSWERED
            else:
                reason = REASON_MUTATION
            return {
                "surface": HTTP_MUTATION_SURFACE,
                "posture": HTTP_MUTATION_POSTURE,
                "posture_source": POSTURE_SOURCE_APP,
                "session": None,
                "subject": _audit_subject(scope),
                "decision": DECISION_REFUSED if refused else DECISION_ALLOWED,
                "reason": reason,
                "detail": record_detail or None,
                "role": role,
            }

        _emit_audit_record(build)
