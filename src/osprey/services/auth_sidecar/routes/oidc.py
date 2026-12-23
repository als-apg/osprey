"""OIDC login and callback for the auth sidecar.

Two routes under the public ``/auth/`` prefix nginx proxies here:
:data:`LOGIN_PATH` starts the handshake for one roster user and
:data:`CALLBACK_PATH` finishes it. Both exist only when the deployment runs
``auth.method: oidc``; in password mode they answer 404, because the factory
includes every route module regardless of method and "this endpoint is not part
of this deployment" is the honest answer.

**The clicked card is the username.** The landing page offers one card per
roster user, so the login route is addressed per user and the callback's job is
not "who is this person" but "is this person the user whose card was clicked".
The identity the IdP asserts is compared against
:meth:`~osprey.services.auth_sidecar.app.AuthSettings.oidc_subject` for *that*
user and nothing else: an identity that maps to no roster user, or to a
different one, is refused with 403. Searching the roster for whichever user the
subject happens to match would turn a mis-click into someone else's terminal,
which is exactly the isolation this sidecar exists to establish. The one
deliberate exception is a *shared* card — a roster entry whose rendered access
rule admits somebody beyond its own user
(:meth:`~osprey.services.auth_sidecar.app.AuthSettings.shared`). That rule is a
set of principals, and each answers for itself: ``roster`` admits any roster
entry's mapped identity, so the callback reverse-matches the asserted identity
against every configured subject and records who opened the card, while
``user:<id>`` and ``domain:<d>`` admit an identity the roster need not carry at
all (:meth:`~osprey.services.auth_sidecar.app.AuthSettings.card_admits`). An
identity no principal covers is refused, and so is one that two of them cover.
The card's role still rides the card: the claims binding decides nothing on a
shared card.

The second deliberate reverse match is the card-less entry (:data:`ENTRY_PATH`),
gated on the pending flow carrying no card: there nobody clicked anything, so
the callback asks every card the one question the card login asks of the card
it names, and unlocks each that admits the identity. It adds no rule: a card
opens there exactly when its own card login, driven by the same token, would
open it, with the same entry.

**Which user was clicked is server-side state.** It travels in the pinned
Starlette session cookie (:data:`PENDING_FLOW_SESSION_KEY`) alongside Authlib's
own ``state``/``nonce``, keyed by the same ``state`` value — never as a query
parameter on the ``redirect_uri``, which the browser could edit between the two
legs of the handshake and thereby pick which roster user a successful IdP login
unlocks. The session cookie is signed with the state secret, so its contents are
the sidecar's own word.

**The identity comes from the verified ID token.** Authlib validates the token's
signature, issuer, audience and nonce before
:meth:`authorize_access_token` returns it as ``token["userinfo"]``; this module
reads the configured claim from there and never calls the userinfo endpoint. The
audience is on that list only because :func:`_claims_options` asks for it —
Authlib checks ``aud`` when the caller names it and not otherwise, so removing
that argument would silently reduce the audience check to the OIDC ``azp`` rule.
A deployment whose IdP carries the mapped claim only at that endpoint therefore
locks out with a log line naming the claim, rather than authorising on a second,
weaker trust path.

**The role comes from the same token, and only from it.** When the deployment
binds roles to an IdP group claim (:class:`RoleBinding`), the claim is read out
of those already-validated claims — the same ones the identity came from — and
resolved by *intersecting* its values with the configured map, which yields the
set of roles this login may carry. The card's own roster role is granted when it
is in that set; only a card naming no role requires the set to hold exactly one,
and refuses several under its own audited category. An empty intersection is
"this deployment maps nothing to what you are in". Picking a member by order is
never done: it would make the granted privilege depend on the order the
provider happened to list groups in. A claim that never arrived — Entra's group
overage strips ``groups`` from the ID token and leaves a pointer to Microsoft
Graph behind — is the missing-claim refusal, not a fallback: the userinfo
endpoint this module refuses to call could not have answered it either.

**Nothing about a failure reaches the browser but its category.** Tokens,
client secrets, and the claim values examined while validating a login never
enter a response or a log line; refusals name the user and the reason class
only. The one identity value that is retained is the accepted subject: a
successful login stores it in the (signed, not encrypted) session cookie and
records it on the success log line, because it is an opaque account identifier
rather than a credential and a later verify subrequest reports it back.
"""

from __future__ import annotations

import json
import logging
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import httpx
from authlib.integrations.starlette_client import OAuth, OAuthError
from fastapi import APIRouter, HTTPException, Query, Request, Response
from fastapi.responses import RedirectResponse

from .. import audit
from ..app import (
    ACCESS_DOMAIN_PREFIX,
    ACCESS_ROSTER,
    ACCESS_USER_PREFIX,
    AuthSettings,
    get_audit_throttle,
    get_revocation_store,
    get_session_codec,
    get_settings,
)
from ..exceptions import InvalidSessionError
from ..identity_headers import is_header_safe, same_domain, same_identity, same_value
from ..return_to import safe_return_to
from ..roster_env import READER_ENTRY_PREFIX
from ..sessions import SESSION_COOKIE_NAME, SessionState
from ..throttle import AttemptThrottle
from .entry import OpenedCard, card_less_next, next_within, opened_response, refuse_no_card
from .login import card_less_redirect
from .recheck import LoginGrant, RecheckRefused, recheck_login, roster_roles

logger = logging.getLogger(__name__)

router = APIRouter()

LOGIN_PATH = "/auth/oidc/login"
"""Starts the handshake for one roster user: ``?user=<name>&next=<return-to>``."""

CALLBACK_PATH = "/auth/oidc/callback"
"""Where the IdP sends the browser back. Registered with the IdP as
:attr:`~osprey.services.auth_sidecar.app.AuthSettings.external_origin` + this
path — both legs must agree on it byte for byte, and the token exchange repeats
it, so it is derived from the deployment's own origin rather than from the
inbound request (which arrives from nginx over loopback and names the wrong
host)."""

CLIENT_NAME = "osprey_oidc"
"""Authlib client name. It namespaces Authlib's own session entries
(``_state_osprey_oidc_<state>``), so it is part of the state cookie's shape."""

ENTRY_PATH = "/auth/oidc/enter"
"""Starts a handshake that names no card; the callback opens whatever admits the identity."""

PENDING_FLOW_SESSION_KEY = "osprey_oidc_pending"
"""State-cookie key holding the in-flight handshake.

Two shapes: ``{"state", "user", "next"}`` for a clicked card, and
``{"state", "own_terminal": True}`` for the card-less sign-in, carrying no user,
plus ``"next"`` only when that sign-in arrived with a validated return-to (the
history page's own sign-in). Both ride the same signed state cookie, so the browser can
neither add the marker nor remove it.

One entry, not a map: Authlib's Starlette integration drops every previous
``_state_*`` entry each time it stores a new one, so a browser can only ever
have one handshake it could complete. A second entry here would outlive the
Authlib data it is paired with and could only ever fail the state check."""

PENDING_OWN_TERMINAL = "own_terminal"
"""The pending-flow key marking a handshake no card was clicked for."""

ENV_ROLE_CLAIM = "OSPREY_AUTH_ROLE_CLAIM"
"""Names the ID-token claim carrying group membership, e.g. ``groups``.

Set from the rendered ``modules.web_terminals.authorization.claims.claim``.
Empty or absent means this deployment binds no roles, and every login resolves
the deny-safe empty role — the shape every ``oidc`` deployment that predates the
``authorization:`` block keeps running in."""

ENV_ROLE_MAP = "OSPREY_AUTH_ROLE_MAP"
"""The claim-value → role table, as one compact JSON object.

JSON rather than a delimited list because the values are the provider's, not
ours: an Entra group id is a GUID, but a Keycloak or LDAP-backed group name can
carry commas, colons and equals signs (``CN=Operators,OU=Groups``), and every
delimiter this could have picked is a character some directory puts inside a
name. Compact (no space after ``:``) so the value stays a plain YAML scalar
where the compose file writes it.

Unreadable content — hand-edited JSON, or JSON of the wrong shape — leaves the
table empty rather than disabling the binding: the claim name is what says
"this deployment binds roles", so an unreadable map refuses every login instead
of silently downgrading them all to the roleless one."""

# --- refusal categories ------------------------------------------------------
#
# Defined in :mod:`~osprey.services.auth_sidecar.audit` beside the rest of the
# closed set — one place enumerates what an operator may find in a record's
# `reason`, rather than each route owning the half it happens to raise. Kept
# addressable under this module's names because these are the categories the
# OIDC flow is read and tested through, and a call site naming its own module
# is what makes a refusal readable at the point of decision.

REASON_UNMAPPED_USER = audit.REASON_UNMAPPED_USER
"""The clicked roster user has no mapped IdP identity at all."""

REASON_NO_ASSERTED_IDENTITY = audit.REASON_NO_ASSERTED_IDENTITY
"""The validated ID token carried no usable value in the identity claim."""

REASON_IDENTITY_MISMATCH = audit.REASON_IDENTITY_MISMATCH
"""The asserted identity belongs to a different roster user, or to none."""

REASON_AMBIGUOUS_IDENTITY = audit.REASON_AMBIGUOUS_IDENTITY
"""More than one authority on a shared card admits the asserted identity."""

REASON_NO_COVERING_PRINCIPAL = audit.REASON_NO_COVERING_PRINCIPAL
"""No principal in the card's access rule covers the asserted identity."""

REASON_UNSAFE_ASSERTED_IDENTITY = audit.REASON_UNSAFE_ASSERTED_IDENTITY
"""A rule would have admitted an identity that cannot be carried in a header."""

REASON_NON_ASCII_SUBJECT = audit.REASON_NON_ASCII_SUBJECT
"""The mapped identity this login matched cannot be carried in a header."""

REASON_UNVALIDATED_TOKEN = audit.REASON_UNVALIDATED_TOKEN
"""The token response carried no ID token, so no claim from it is trustworthy."""

REASON_HOSTED_DOMAIN_MISMATCH = audit.REASON_HOSTED_DOMAIN_MISMATCH
"""The token's hosted-domain claim disagrees with the identity it asserts."""

REASON_UNVERIFIED_EMAIL = audit.REASON_UNVERIFIED_EMAIL
"""The provider asserted an address it explicitly declined to vouch for."""

REASON_MISSING_ROLE_CLAIM = audit.REASON_MISSING_ROLE_CLAIM
"""The group claim did not arrive, or arrived in a shape carrying no value."""

REASON_UNMAPPED_ROLE_CLAIM = audit.REASON_UNMAPPED_ROLE_CLAIM
"""No value in the group claim is mapped to a role by this deployment."""

REASON_AMBIGUOUS_ROLE_CLAIM = audit.REASON_AMBIGUOUS_ROLE_CLAIM
"""The group claim maps to more than one distinct role and the card names none to
choose among them."""

REASON_UNSAFE_ROLE = audit.REASON_UNSAFE_ROLE
"""The resolved role cannot be carried in an identity header."""


@dataclass(frozen=True)
class RoleBinding:
    """How this deployment turns an IdP group claim into one role.

    Parsed from the two environment variables the rendered compose file exports
    (:data:`ENV_ROLE_CLAIM`, :data:`ENV_ROLE_MAP`) and cached on ``app.state``,
    on the same pattern as the Authlib client — the sidecar's other settings
    live on :class:`~osprey.services.auth_sidecar.app.AuthSettings`, and these
    two belong there the moment that class grows them; until then this is the
    one place that reads them, and the factory or a test can install a binding
    directly to bypass the environment entirely.

    Attributes:
        claim: The ID-token claim carrying group membership. Empty when the
            deployment binds no roles.
        claim_map: ``{claim value: role}``. Every role in it is a role the
            render declared; the sidecar does not re-check that, because it
            never sees the render table.
    """

    claim: str = ""
    claim_map: Mapping[str, str] = field(default_factory=dict)

    @property
    def configured(self) -> bool:
        """Whether this deployment binds roles at all.

        True if *either* half is set. Half a binding cannot resolve anything, so
        it denies: a deployment that named a claim but lost its table, or shipped
        a table with no claim to read it from, is misconfigured in a way that
        must not read as "this deployment has no roles" — that reading would turn
        a broken authorization block into an unauthorized login.
        """
        return bool(self.claim or self.claim_map)

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> RoleBinding:
        """Parse the binding out of ``env`` (default :data:`os.environ`).

        Never raises: like every other setting this service reads, a malformed
        value degrades to the fail-closed reading rather than taking the sidecar
        down — an unreadable table refuses logins, and a healthcheck that still
        answers is what lets an operator find out why.

        Args:
            env: Environment mapping to read. Defaults to the process
                environment, which is what the container actually runs on.

        Returns:
            The parsed binding.
        """
        source: Mapping[str, str] = os.environ if env is None else env
        claim = (source.get(ENV_ROLE_CLAIM) or "").strip()
        raw = (source.get(ENV_ROLE_MAP) or "").strip()

        claim_map: dict[str, str] = {}
        if raw:
            try:
                parsed = json.loads(raw)
            except ValueError:
                logger.warning(
                    "%s is not readable as JSON: no group maps to a role, so every oidc login "
                    "that needs one will be refused",
                    ENV_ROLE_MAP,
                )
            else:
                if isinstance(parsed, dict):
                    claim_map = {
                        key: value
                        for key, value in parsed.items()
                        # Entries that are not string→string cannot have come
                        # from the render, and a non-string key could never
                        # match a claim value anyway. Dropped rather than
                        # refused: what remains is a strictly smaller table, so
                        # the failure direction is still "no role", never "the
                        # wrong role".
                        if isinstance(key, str) and isinstance(value, str) and key and value
                    }
                else:
                    logger.warning(
                        "%s is not a JSON object: no group maps to a role, so every oidc login "
                        "that needs one will be refused",
                        ENV_ROLE_MAP,
                    )

        return cls(claim=claim, claim_map=claim_map)


def _role_binding(request: Request) -> RoleBinding:
    """The app's one role binding, parsed on first use and cached.

    Cached on ``app.state`` rather than at module scope for the reason
    :func:`_oauth_client` is: two apps in one process must not share the first
    one's authorization table. Tests (and, later, the factory) assign
    ``app.state.role_binding`` before the first request.
    """
    binding = getattr(request.app.state, "role_binding", None)
    if binding is None:
        binding = RoleBinding.from_env()
        request.app.state.role_binding = binding
    return binding


def _claim_values(raw: Any) -> tuple[str, ...]:
    """The usable values in a group claim, whatever shape it arrived in.

    Providers disagree about the shape and both spellings are legitimate: Entra
    and Keycloak send an array (of GUIDs and of names respectively), while a
    deployment mapping a single app role commonly sends a bare string.

    Anything else — an object, a number, ``null`` — yields nothing, which the
    caller reads as "the claim did not arrive". Non-string entries inside an
    array are dropped rather than poisoning the strings beside them: a value
    that is not a string could never match a key of the table, so dropping it
    cannot widen what the login resolves to.

    Args:
        raw: The claim's value as it came out of the validated ID token.

    Returns:
        The non-empty string values, in arrival order.
    """
    if isinstance(raw, str):
        return (raw,) if raw else ()
    if isinstance(raw, (list, tuple)):
        return tuple(value for value in raw if isinstance(value, str) and value)
    return ()


def _claim_names(claims: Mapping[str, Any]) -> str:
    """The names of the claims that arrived, sorted, for a diagnostic line.

    Names only, never values: a claim value can be an email address, a display
    name, or a whole group membership, and none of that belongs in a service
    log. The names alone are what makes the missing-claim refusal actionable —
    seeing ``_claim_names`` where ``groups`` was expected *is* the Entra overage
    diagnosis.
    """
    return ", ".join(sorted(str(name) for name in claims))


HOSTED_DOMAIN_CLAIM = "hd"
"""Google's hosted-domain claim: the Workspace domain a token was issued under.

Read only as corroboration for the identity in the same token, never as the
grant itself — the domain a login is *admitted* by is the one an admission rule
names, and that rule is evaluated against the asserted identity.
"""

EMAIL_VERIFIED_CLAIM = "email_verified"
"""The claim by which a provider vouches for the address it asserts."""


@dataclass(frozen=True)
class TokenAdmission:
    """Whether a verified ID token may be used for rule-based admission at all.

    Attributes:
        admissible: ``True`` when neither login-only check objected. It does not
            say the login is allowed — the card's principal set decides that.
        reason: The audit category naming the check that refused, or ``""`` when
            nothing did. Carried so the caller files the refusal under the
            category the operator has to act on rather than a generic one.
    """

    admissible: bool
    reason: str = ""


def token_admissible(claims: Mapping[str, Any], *, identity_claim: str) -> TokenAdmission:
    """Whether ``claims`` may be used to admit a login by rule. Login-only.

    Two checks that can be made **once**, here, and never again: the claims of
    an ID token are read at the callback and are not persisted, so nothing
    downstream — least of all ``/verify``, which re-runs the admission rule on
    every subrequest — can revisit them. That asymmetry is why this gate is a
    separate function from the rule evaluation itself and is deliberately not
    named after it: what it answers is "is this token's own story consistent
    enough to admit anybody on", asked at the one moment the token exists.

    The first check is corroboration. A token carrying Google's ``hd`` claim
    states the hosted domain it was issued under; when the asserted identity is
    an address, that address's domain has to be the same one. One token saying
    two different things about where its subject belongs is refused rather than
    reconciled, because admitting on either half would admit a login the other
    half contradicts. An identity that names no domain at all — a ``sub`` like
    ``idp|alice``, a directory GUID, anything a deployment mapping on a
    non-email claim asserts — contradicts nothing and passes: no ``domain:``
    principal can admit a value with no domain in it either, so there is
    nothing here for the cross-check to protect. An identity claim that carries
    no usable value *is* refused when ``hd`` is present: a token asserting a
    hosted domain and no identity is the self-contradiction this check exists
    for. Callers resolve the asserted identity before reaching this gate, so
    that arm is the closed answer to a token no login could have used anyway.

    The second check is what the provider will stand behind. An explicit
    ``email_verified`` of false refuses; an absent claim does not, because
    reading silence as a denial would lock out every deployment whose IdP does
    not emit it. Both the JSON boolean and the string spelling ``"false"`` are
    read as that explicit false — the string is the one non-boolean shape whose
    meaning is unambiguous, and admitting a login the provider declined to
    vouch for on an encoding difference is the wrong direction to be wrong in.
    Every other shape says nothing and passes.

    ``hd`` is checked first, so a token failing both is filed under the
    disagreement rather than the unverified address: the contradiction is the
    finding an operator can act on.

    Args:
        claims: The claims of an ID token Authlib has already validated. Read,
            never logged: an identity value belongs in neither a log line nor a
            ledger record.
        identity_claim: The name of the claim this deployment maps identities
            on, as configured — ``sub`` unless the deployment says otherwise.

    Returns:
        A :class:`TokenAdmission` naming the check that refused, if one did.
        Never raises: it answers a yes-or-no question about untrusted input.
    """
    hosted_domain = claims.get(HOSTED_DOMAIN_CLAIM)
    if isinstance(hosted_domain, str) and hosted_domain:
        asserted = claims.get(identity_claim)
        if not isinstance(asserted, str) or not asserted:
            return TokenAdmission(admissible=False, reason=REASON_HOSTED_DOMAIN_MISMATCH)
        # Whether the identity names a mailbox in a domain is asked here, on
        # the same terms `same_domain` asks it, so the values this gate
        # cross-checks are exactly the ones a `domain:` principal could admit.
        # The comparison itself stays in the comparator, which owns the
        # ASCII-only fold the authored value went through at render time.
        local, separator, asserted_domain = asserted.rpartition("@")
        if separator and local and asserted_domain and not same_domain(asserted, hosted_domain):
            return TokenAdmission(admissible=False, reason=REASON_HOSTED_DOMAIN_MISMATCH)

    verified = claims.get(EMAIL_VERIFIED_CLAIM)
    if verified is False or (isinstance(verified, str) and verified.strip().lower() == "false"):
        return TokenAdmission(admissible=False, reason=REASON_UNVERIFIED_EMAIL)

    return TokenAdmission(admissible=True)


FOLDED_DETAIL_KEY = "folded_refusals"
"""Ledger detail naming how many refusals a filed record stands in for.

``folded_refusals=417`` on a record means 417 further refusals for that same
user arrived while its window was held open and were not filed. Zero folds
carry no note at all, so an ordinary record reads exactly as it did before —
the key appears only where something *was* suppressed. See
:class:`_LedgerBound`.
"""


@dataclass(frozen=True)
class _LedgerBound:
    """The window that bounds how often the ledger repeats one refusal.

    Not the login throttle. This one is grown by refusals that were never
    evaluated, which is precisely what
    :mod:`~osprey.services.auth_sidecar.throttle` forbids doing to the window
    that decides logins — doing it there would let anyone spamming
    ``/auth/oidc/login?user=<roster user>`` delay that operator's real login.
    The app builds a second instance for this use alone
    (:func:`~osprey.services.auth_sidecar.app.get_audit_throttle`), so the two
    key spaces can never meet however the routes are later rewired.

    Attributes:
        throttle: The app's audit window, keyed on the roster user.
        folded: How many refusals have been suppressed for each user since the
            last record was filed for them. Bounded by the roster: every caller
            has already checked the name against it.
    """

    throttle: AttemptThrottle
    folded: dict[str, int]

    def file_or_fold(self, user: str) -> int | None:
        """Whether to file this refusal, and what it stands in for if so.

        Returns:
            ``None`` when the window is open and this refusal is folded into
            the record already filed; otherwise how many refusals were folded
            since that record — ``0`` when this is simply the next one.
        """
        if self.throttle.retry_after(user) > 0:
            self.folded[user] = self.folded.get(user, 0) + 1
            return None
        self.throttle.record_failure(user)
        return self.folded.pop(user, 0)


def _ledger_bound(request: Request) -> _LedgerBound:
    """The app's ledger window, paired with its per-user fold counts.

    The counts are cached on ``app.state`` for the reason
    :func:`_role_binding` caches there: two apps in one process must not share
    the first one's state. The window itself is built by the factory.
    """
    folded = getattr(request.app.state, "folded_refusals", None)
    if folded is None:
        folded = {}
        request.app.state.folded_refusals = folded
    return _LedgerBound(throttle=get_audit_throttle(request), folded=folded)


def _folded_detail(detail: str | None, folded: int) -> str | None:
    """``detail`` with the fold count appended, or unchanged when nothing was folded."""
    if folded <= 0:
        return detail
    note = f"{FOLDED_DETAIL_KEY}={folded}"
    return note if detail is None else f"{detail}; {note}"


def _refuse_login(
    user: str,
    *,
    reason: str,
    message: str,
    detail: str | None = None,
    bound: _LedgerBound | None = None,
    status_code: int = 403,
) -> HTTPException:
    """Audit a refused login and return the response to raise for it.

    Returned rather than raised so the call site reads as the refusal it is
    (``raise _refuse_login(...)``) and keeps its own log line, which says the
    same thing in the operator's language.

    **``bound`` bounds the ledger, not the answer.** The refusals reachable
    *before* the token exchange cost an unauthenticated caller one GET apiece —
    ``/auth/oidc/login?user=<a roster user with no mapped subject>`` is a free
    request that would otherwise append a record every time. The file is
    root-owned in a directory nothing else binds, so nobody inside the
    deployment can rotate or truncate it; unbounded append at request rate is
    disk pressure against the audit zone and it buries the genuine refusals an
    operator greps for. Passing the bound records the *first* refusal in each
    window and folds the rest into it. The refusal itself is unchanged: the
    caller gets the same status and the same message every time, because the
    decision has not changed either — only the number of times the ledger says
    so.

    **A folded refusal is still countable.** What is suppressed is the record,
    not the fact: the next record filed for that user carries
    ``folded_refusals=<n>`` naming how many arrived in between. That matters
    because an attacker holding a user's window open with one category masks a
    genuine refusal of another for the same name — the ledger cannot show that
    category, but it can show that the silence was not quiet, so a reader can
    tell one refusal from four hundred.

    Post-exchange refusals pass no bound. Reaching one costs a full IdP round
    trip, so they are not free to generate, and they are the records that
    describe a login that actually authenticated.

    Args:
        user: The roster user whose login is being refused.
        reason: One of this module's ``REASON_*`` categories.
        message: What the browser is told. A category, never a value.
        detail: Supplementary context for the ledger — config keys and role
            names only, never a claim value.
        bound: The app's ledger window, on the pre-exchange refusals that an
            unauthenticated caller can reach at request rate.
        status_code: The status to raise. 403 for a login this deployment
            refuses; 502 where the *provider's* answer is what failed.

    Returns:
        The exception to raise.
    """
    if bound is None:
        audit.record_login_refusal(user=user, reason=reason, detail=detail)
    else:
        folded = bound.file_or_fold(user)
        if folded is not None:
            audit.record_login_refusal(
                user=user, reason=reason, detail=_folded_detail(detail, folded)
            )
    return HTTPException(status_code=status_code, detail=message)


def _mapped_roles(request: Request, *, user: str, claims: Mapping[str, Any]) -> frozenset[str]:
    """Every role ``claims`` maps to, or the empty set when none is bound.

    Which of them the login carries is :func:`~.recheck.recheck_login`'s
    decision, since only it knows the role the clicked card was built as.

    Args:
        request: The callback request, carrying the app's role binding.
        user: The roster user being logged in.
        claims: The validated ID token's claims.

    Returns:
        The mapped roles, every one header-safe, or ``frozenset()`` for a
        deployment that binds no roles.

    Raises:
        HTTPException: 403, audited, when the claim is missing, maps to nothing,
            or names a role that could not be carried in an identity header.
    """
    binding = _role_binding(request)
    if not binding.configured:
        return frozenset()

    logger.debug(
        "oidc callback for %r: the ID token carried these claims: %s", user, _claim_names(claims)
    )

    values = _claim_values(claims.get(binding.claim)) if binding.claim else ()
    if not values:
        logger.warning(
            "oidc callback refused for %r: the ID token carries no usable %r claim; it carried: %s",
            user,
            binding.claim,
            _claim_names(claims),
        )
        raise _refuse_login(
            user,
            reason=REASON_MISSING_ROLE_CLAIM,
            message="the identity provider asserted no group membership",
            # A binding with a map but no claim NAME reaches here too, and it is
            # a different fault from a genuine overage: naming the variable that
            # is missing is what tells the operator to look at their own render
            # rather than at their IdP. Both are config keys, never values.
            detail=binding.claim or ENV_ROLE_CLAIM,
        )

    # Intersection, not first match: the granted privilege must not depend on
    # the order the provider listed groups in.
    roles = frozenset(binding.claim_map[value] for value in values if value in binding.claim_map)

    if not roles:
        logger.warning(
            "oidc callback refused for %r: no role is mapped to any value of the %r claim",
            user,
            binding.claim,
        )
        raise _refuse_login(
            user,
            reason=REASON_UNMAPPED_ROLE_CLAIM,
            message="no role is mapped to this account's group membership",
            detail=binding.claim or None,
        )

    # Header safety is settled for EVERY candidate before anything else reads a
    # role name, not just for the one that is granted. Two reasons: a map that
    # names an uncarryable role is a poisoned table whatever the intersection
    # turns out to be, and the mapped role names are recorded in the login
    # record's `detail` (`_mapped_roles_detail`) — so an unchecked candidate
    # would be a deployer-supplied string with CR and LF in it landing in a
    # field that bounds length but validates no charset.
    if any(not is_header_safe(candidate) for candidate in roles):
        logger.warning(
            "oidc callback refused for %r: a role mapped to the %r claim cannot be carried in "
            "an identity header",
            user,
            binding.claim,
        )
        raise _refuse_login(
            user,
            reason=REASON_UNSAFE_ROLE,
            message="the role this login resolved to cannot be carried",
            # The claim name, never the offending role name: the value is the
            # deployment's own config, and it is the thing that must not reach
            # a record unvalidated.
            detail=binding.claim or None,
        )

    return roles


def _mapped_roles_detail(roles: frozenset[str]) -> str | None:
    """The record's ``detail`` naming several mapped roles, or ``None`` for one.

    Role names are this deployment's own identifiers — the actionable half —
    while the group values that produced them are the IdP's and stay out of the
    ledger. Every name here passed the header-safety gate in
    :func:`_mapped_roles`, so the join cannot carry a control character.
    """
    if len(roles) > 1:
        return "mapped_roles=" + ",".join(sorted(roles))
    return None


def _discovery_url(issuer: str) -> str:
    """The OIDC discovery document for ``issuer``."""
    return f"{issuer.rstrip('/')}/.well-known/openid-configuration"


def _require_oidc_mode(settings: AuthSettings) -> None:
    """Refuse with 404 unless this deployment authenticates with OIDC.

    Raises:
        HTTPException: 404 in password mode. Not 403: the endpoint is not part
            of this deployment's surface at all, and saying "forbidden" would
            imply an identity was evaluated.
    """
    if settings.method != "oidc":
        raise HTTPException(status_code=404, detail="this deployment does not use OIDC login")


def _oauth_client(request: Request) -> Any:
    """The app's one Authlib client, built on first use and cached.

    Cached on ``app.state`` rather than at module scope: two apps in one process
    (every test that builds a second one) would otherwise share a client
    configured for the first app's issuer and credentials. Building it lazily
    also keeps the discovery fetch off the factory's path — the sidecar starts
    and answers its healthcheck whether or not the IdP is reachable — and the
    cached client holds the fetched metadata, so discovery happens once rather
    than per login.

    Tests replace it by assigning ``app.state.oidc_client`` before the first
    request.
    """
    client = getattr(request.app.state, "oidc_client", None)
    if client is not None:
        return client

    settings = get_settings(request)
    registry = OAuth()
    registry.register(
        name=CLIENT_NAME,
        server_metadata_url=_discovery_url(settings.oidc_issuer or ""),
        client_id=settings.oidc_client_id,
        client_secret=settings.oidc_client_secret,
        # The scope list the deployment authored (or the sidecar's default when
        # it authored none). Authlib takes it as one space-separated string.
        client_kwargs={"scope": " ".join(settings.oidc_scopes)},
    )
    client = registry.create_client(CLIENT_NAME)
    request.app.state.oidc_client = client
    return client


def _claims_options(settings: AuthSettings) -> dict[str, dict[str, list[str]]]:
    """Which ID-token claims Authlib must check, and against what.

    **``aud`` is only checked when it is named here.** Authlib's own default
    supplies ``iss`` and nothing else, so without this an ID token minted for a
    *different* relying party validates as long as it carries an ``azp`` naming
    this client — the OIDC ``azp`` rule is then the only thing standing in the
    way, and an IdP emits ``azp`` at its discretion. Naming ``aud`` makes the
    audience check this deployment's own rather than a side effect of a claim
    that may never arrive.

    **``iss`` is repeated here because this mapping replaces Authlib's default
    rather than extending it.** Omitting it would trade the audience hole for an
    issuer one.

    **The group claim is deliberately absent.** This is a validation contract —
    "these claims must be present and must equal these values" — and a group
    claim has no expected value to check against: naming it here would demand
    every roster user carry the same membership. Its own absence is a decision
    :func:`_mapped_roles` makes, with a category and an audit record; Authlib's
    would be an unvalidatable-token 502 that says nothing about roles.

    Both spellings of the issuer are accepted. OIDC Discovery requires the
    published ``issuer`` to equal the prefix its document was fetched from, and
    :func:`_discovery_url` strips one trailing slash off that prefix — so a
    deployment whose configured issuer differs from the IdP's published one by
    exactly that character is correctly configured, and locking it out would be
    this function inventing a requirement neither party has.

    Args:
        settings: The deployment's settings. Both values it reads are
            deployment-wide requirements in OIDC mode, so the configuration
            guard has already refused every request that could reach here
            without them.

    Returns:
        A ``claims_options`` mapping for
        :meth:`authorize_access_token`.
    """
    issuer = (settings.oidc_issuer or "").strip()
    trimmed = issuer.rstrip("/")
    return {
        "iss": {"values": [issuer] if issuer == trimmed else [issuer, trimmed]},
        "aud": {"values": [settings.oidc_client_id]},
    }


def _claims_request(settings: AuthSettings, binding: RoleBinding) -> dict[str, Any] | None:
    """The OIDC ``claims`` request parameter, or ``None`` when it is not asked for.

    OIDC Core §5.4 lets a provider deliver scope-requested claims from the
    UserInfo endpoint rather than in the ID token, and a provider that reads
    the section strictly (Connect2id, for one) does exactly that under the
    code flow. This sidecar reads the identity only from the signed ID token
    and never calls UserInfo, so against such a provider ``scopes`` alone
    produces a token with no identity claim and every login is refused. The
    ``claims`` parameter (§5.5) is the spec's own way to ask for a claim *in
    the ID token*, and this is that request — built from the claims this
    sidecar actually reads, so a deployment turns it on with one boolean and
    never hand-writes claims JSON that could drift from what the callback
    checks.

    Every member goes under ``id_token``, never ``userinfo``. The identity
    claim is **essential**: without it the login is refused, which is what
    the spec's ``essential`` means. ``email_verified`` is asked for
    voluntarily when the identity is an address, because
    :func:`token_admissible` reads it. The role-binding claim is asked for
    voluntarily when the deployment binds roles, because
    :func:`_mapped_roles` needs it — voluntary, not essential, because its
    absence has its own audited category and a provider refusing the whole
    request over a missing group claim would hide it.

    ``hd`` is not requested: it is Google's own claim and Google sends it
    unasked, while naming it to a provider that does not know it invites a
    refusal of the whole request for a claim that is only ever corroboration.

    Off by default (:data:`~osprey.services.auth_sidecar.app.ENV_OIDC_CLAIMS_IN_ID_TOKEN`):
    the parameter is optional in the spec, many providers ignore it, and one
    may reject an authorization request that carries it. With the flag off
    the authorization URL is exactly what it was before this existed.

    Args:
        settings: The deployment's settings; ``oidc_claims_in_id_token`` is
            the switch and ``oidc_claim`` the identity claim asked for.
        binding: The deployment's role binding, whose ``claim`` is added
            when :attr:`RoleBinding.configured`.

    Returns:
        The parameter as a mapping ready for :func:`json.dumps`, or ``None``
        when the deployment does not ask for it.
    """
    if not settings.oidc_claims_in_id_token:
        return None
    identity = (settings.oidc_claim or "").strip()
    id_token: dict[str, Any] = {identity: {"essential": True}}
    if identity == "email":
        id_token[EMAIL_VERIFIED_CLAIM] = None
    if binding.configured and binding.claim and binding.claim != identity:
        id_token[binding.claim] = None
    return {"id_token": id_token}


def _current_session(request: Request) -> SessionState:
    """The browser's auth session, or a fresh one.

    An unreadable cookie — tampered, stale-keyed, or from a retired payload
    version — is not an error here: it carries no authorisation, so the login
    it is about to be replaced by starts from an empty session.

    **A revoked session id is not inherited.** Logout revokes by id and verify
    refuses every cookie carrying a revoked one, so a callback that kept the id
    would re-sign a cookie verify then rejects — and the next handshake would
    inherit it again, locking the browser out of the terminal it just
    authenticated for until the entry expired. Retiring the id here is what makes
    a logout followed by a fresh login mean what it says.
    """
    codec = get_session_codec(request)
    raw = request.cookies.get(SESSION_COOKIE_NAME)
    if not raw:
        return codec.new_state()
    try:
        state = codec.decode(raw)
    except InvalidSessionError:
        logger.info("discarding an unreadable auth session cookie during oidc login")
        return codec.new_state()

    if get_revocation_store(request).is_revoked(state.session_id):
        logger.info("starting a new session: the cookie presented at oidc login had been revoked")
        return codec.new_state()
    return state


async def _start_handshake(
    request: Request, settings: AuthSettings, pending: dict[str, Any]
) -> RedirectResponse:
    """Send the browser to the IdP, remembering ``pending`` for the callback.

    Args:
        request: The inbound request, whose state cookie carries the handshake.
        settings: The deployment's frozen settings.
        pending: What the callback needs to know about this handshake — the
            clicked card and return-to, or the card-less marker. ``state`` is
            added here.

    Returns:
        A redirect to the IdP's authorization endpoint.

    Raises:
        HTTPException: 502 when the issuer's discovery document cannot be
            fetched or read.
    """
    client = _oauth_client(request)
    redirect_uri = f"{settings.external_origin}{CALLBACK_PATH}"

    # Deliberately not `authorize_redirect`, which is these three steps with the
    # state value kept inside it. The state is what binds this handshake to
    # `pending`, so this function needs it in hand.
    #
    # Authlib forwards any extra keyword into the authorization URL's query,
    # which is how the OIDC `claims` request parameter travels when the
    # deployment asks for one. Passed only then, so a deployment that does not
    # sends no `claims` parameter.
    extra: dict[str, str] = {}
    claims_request = _claims_request(settings, _role_binding(request))
    if claims_request is not None:
        extra["claims"] = json.dumps(claims_request, separators=(",", ":"))
    try:
        authorization = await client.create_authorization_url(redirect_uri, **extra)
    except httpx.HTTPError:
        logger.warning("oidc login failed: the issuer's discovery document is unreachable")
        raise HTTPException(
            status_code=502, detail="the identity provider could not be reached"
        ) from None
    except Exception as exc:
        # Reached, not defensive: a discovery document that is served but wrong
        # — HTML from a captive portal, JSON with no authorization_endpoint —
        # raises out of Authlib rather than out of httpx, and a mistyped issuer
        # is where that shows up first. Same reasoning as the callback's broad
        # arm, and the same discipline: class name only, never the response.
        logger.warning(
            "oidc login failed: the issuer's discovery document is unusable (%s)",
            type(exc).__name__,
        )
        raise HTTPException(
            status_code=502, detail="the identity provider's configuration could not be read"
        ) from None

    await client.save_authorize_data(request, redirect_uri=redirect_uri, **authorization)
    request.session[PENDING_FLOW_SESSION_KEY] = {"state": authorization["state"], **pending}
    return RedirectResponse(authorization["url"], status_code=302)


@router.get(LOGIN_PATH)
async def oidc_login(
    request: Request,
    user: str = Query(..., description="Roster user whose card was clicked"),
    return_to: str | None = Query(None, alias="next", description="Same-origin path to return to"),
) -> Response:
    """Redirect to the IdP to authenticate as ``user``.

    Args:
        request: The inbound request.
        user: The roster user being logged in.
        return_to: Where to send the browser after a successful callback.

    Returns:
        A redirect to the IdP's authorization endpoint.

    Raises:
        HTTPException: 404 when this deployment is not in OIDC mode or ``user``
            is not on the roster; 403 when ``user`` has no mapped IdP identity
            — for a shared card, when its access rule could admit nobody —
            because the handshake could only end in a refusal, so it does not
            start; 502 when the issuer's discovery document cannot be fetched
            or read.
    """
    settings = get_settings(request)
    _require_oidc_mode(settings)

    if settings.landing_context_path:
        # `landing.visibility: signed_in`: the roster is not public, so the
        # answer below may not depend on whether `user` is on it. The card-less
        # handshake opens every card the identity is admitted to, this one
        # included when it is.
        return card_less_redirect(return_to, settings)
    if not settings.knows_user(user):
        # Not a login decision but a routing error: no login was attempted for
        # this name, because this deployment has no card for it. Under a public
        # landing page the roster is public (that page lists it), so saying so
        # leaks nothing; under `signed_in` the branch above answers first — and
        # the asymmetry with the password path, where a name that was never on
        # the roster IS recorded under `bad_credential`, is deliberate: there a
        # credential was evaluated, and refusing to say which of three reasons
        # applied is what keeps the ledger from enumerating accounts.
        raise HTTPException(status_code=404, detail="no such user")
    if settings.shared(user):
        # A shared card is opened by somebody other than its own user, so its
        # own mapping is not what decides whether the handshake is worth
        # starting — its access rule is, and each kind of principal answers
        # that question differently. A `user:` or `domain:` principal is
        # answerable from the asserted identity alone and needs no roster
        # mapping anywhere, so a card naming one always starts. `roster` is
        # opened by whichever roster entry's mapped identity the IdP asserts,
        # so one mapped entry anywhere on the roster is what it needs. Only a
        # card whose rule can admit nobody could end nowhere but in a refusal
        # — which is also where an unreadable rule lands, since it degrades to
        # a set admitting nobody rather than to the card's own user.
        principals = settings.access(user)
        if not any(
            member.startswith((ACCESS_USER_PREFIX, ACCESS_DOMAIN_PREFIX)) for member in principals
        ):
            if ACCESS_ROSTER not in principals:
                logger.warning(
                    "oidc login refused for shared card %r: its access rule admits nobody", user
                )
                raise _refuse_login(
                    user,
                    reason=REASON_UNMAPPED_USER,
                    message="this card's access rule admits nobody",
                    # Reachable by an unauthenticated GET, one per record.
                    bound=_ledger_bound(request),
                )
            if not settings.oidc_subjects:
                logger.warning(
                    "oidc login refused for shared card %r: no roster entry carries a mapped "
                    "identity",
                    user,
                )
                raise _refuse_login(
                    user,
                    reason=REASON_UNMAPPED_USER,
                    message="no roster entry carries a mapped identity",
                    # Reachable by an unauthenticated GET, one per record.
                    bound=_ledger_bound(request),
                )
    elif settings.oidc_subject(user) is None:
        logger.warning("oidc login refused for %r: no IdP identity is mapped to that user", user)
        raise _refuse_login(
            user,
            reason=REASON_UNMAPPED_USER,
            message="this user has no mapped identity provider",
            # Reachable by an unauthenticated GET, one request per record.
            bound=_ledger_bound(request),
        )

    target = safe_return_to(
        return_to, user, flow="oidc login", history_origin=settings.history_origin
    )
    return await _start_handshake(request, settings, {"user": user, "next": target})


@router.get(ENTRY_PATH)
async def oidc_enter(
    request: Request,
    return_to: list[str] | None = Query(None, alias="next"),
) -> Response:
    """Redirect to the IdP for a sign-in that names no card.

    A validated ``next`` — the hop from ``/auth/enter`` forwards it — is kept in
    the pending flow, and the callback returns the browser there.

    There is no pre-check, unlike :func:`oidc_login`: which card the identity
    opens is known only after the token exchange, so a roster that maps nobody
    and names no ``user:`` or ``domain:`` principal ends in the ``no_card``
    refusal after one round trip to the provider.

    Args:
        request: The inbound request.
        return_to: Where to return after the sign-in. Exactly one value is
            read; none or several mean none.

    Returns:
        A redirect to the IdP's authorization endpoint.

    Raises:
        HTTPException: 404 when this deployment is not in OIDC mode; 502 when
            the issuer's discovery document cannot be fetched or read.
    """
    settings = get_settings(request)
    _require_oidc_mode(settings)
    pending: dict[str, Any] = {PENDING_OWN_TERMINAL: True}
    target = card_less_next(return_to[0] if return_to and len(return_to) == 1 else None, settings)
    if target:
        pending["next"] = target
    return await _start_handshake(request, settings, pending)


async def _validated_claims(
    request: Request, settings: AuthSettings, *, subject: str
) -> tuple[Mapping[str, Any], str]:
    """Exchange the code and read the asserted identity out of the ID token.

    Args:
        request: The callback request, carrying the IdP's ``code``.
        settings: The deployment's frozen settings.
        subject: What the two audited refusals here file under — the clicked
            card on the card path, :data:`~.audit.SIGN_IN_SUBJECT` on the
            card-less one.

    Returns:
        The validated claims and the asserted identity.

    Raises:
        HTTPException: 400 when the IdP rejected the login; 502 when it is
            unreachable, its response does not validate, or it carried no ID
            token (audited); 403 when the token asserts no identity (audited).
    """
    client = _oauth_client(request)
    try:
        token = await client.authorize_access_token(
            request, claims_options=_claims_options(settings)
        )
    except OAuthError as exc:
        # The IdP reported an error, or Authlib's own state check failed.
        logger.warning("oidc callback rejected by the authorization step: %s", type(exc).__name__)
        raise HTTPException(
            status_code=400, detail="the identity provider rejected the login"
        ) from None
    except httpx.HTTPError:
        logger.warning(
            "oidc callback failed: the identity provider's token endpoint is unreachable"
        )
        raise HTTPException(
            status_code=502, detail="the identity provider could not be reached"
        ) from None
    except Exception as exc:  # ID-token validation: signature, issuer, audience, nonce, claims.
        # Deliberately broad. The concrete types come from whichever JWT library
        # the installed Authlib delegates to, and pinning them here would turn a
        # dependency bump into a 500 on a token that should simply be refused.
        # Only the class name is logged: an exception from claim validation can
        # carry claim material, and none of it belongs in the service log.
        logger.warning(
            "oidc callback rejected: the ID token did not validate (%s)", type(exc).__name__
        )
        raise HTTPException(
            status_code=502, detail="the identity provider's response could not be validated"
        ) from None

    if "id_token" not in token:
        # Authlib fills `token["userinfo"]` with the PARSED, validated ID token
        # only when the token response carried an `id_token` (and the state a
        # nonce). Without one, that key is never written — and whatever the
        # token endpoint's own JSON body happened to carry under the name
        # `userinfo` would flow straight through as claims: unsigned, never
        # seen by `_claims_options`, and now load-bearing for a ROLE. An OAuth2
        # provider where an OIDC one was configured is a deployment fault of
        # the same class as an ID token that fails validation, so it is refused
        # the same way rather than continuing on the access token alone.
        logger.warning(
            "oidc callback rejected for %r: the token response carried no ID token", subject
        )
        # Filed, unlike the validation arms above it: this is the one refusal in
        # the module driven by a hostile or substituted token endpoint rather
        # than by configuration, which makes it the closest thing this service
        # has to an attack signal — and the one denial an operator would want to
        # investigate from the ledger rather than from a log line. The status
        # stays 502: the record does not change the answer, and what failed is
        # the provider's response, not this user's login.
        raise _refuse_login(
            subject,
            reason=REASON_UNVALIDATED_TOKEN,
            message="the identity provider's response could not be validated",
            status_code=502,
        )

    claims = token.get("userinfo") or {}
    asserted = claims.get(settings.oidc_claim)
    if not isinstance(asserted, str) or not asserted:
        logger.warning(
            "oidc callback refused for %r: the ID token carries no usable %r claim",
            subject,
            settings.oidc_claim,
        )
        raise _refuse_login(
            subject,
            reason=REASON_NO_ASSERTED_IDENTITY,
            message="the identity provider asserted no identity",
            # The claim *name* is configuration and is what an operator has to
            # change; the value that was (not) in it never enters the record.
            detail=settings.oidc_claim,
        )
    return claims, asserted


@dataclass(frozen=True)
class CardAdmission:
    """What one validated identity is admitted to on one card.

    Attributes:
        card: The roster card the entry unlocks.
        grant: The identity matrix's answer: the subject, role and role source
            the entry carries.
        opener: The roster entry whose mapped identity opened a shared card,
            the card itself when its own subject matched there, and ``""`` on
            an own card or a rule-admitted login.
        admitted_identity: The asserted identity a ``user:``/``domain:``
            principal admitted, and ``""`` on every other login.
        detail: The success record's ``detail``: the opener on a shared card,
            the mapped roles when an own card's token mapped to several, or
            ``None``.
    """

    card: str
    grant: LoginGrant
    opener: str
    admitted_identity: str
    detail: str | None


def _card_admission(
    request: Request,
    settings: AuthSettings,
    *,
    card: str,
    asserted: str,
    claims: Mapping[str, Any],
) -> CardAdmission:
    """Decide what ``asserted`` may open on ``card``, or refuse it.

    The callback's own per-card decision, called by both the card path and the
    card-less path, so the rule deciding who opens which card is spelled once.
    Every refusal is filed through :func:`_refuse_login` and is post-exchange,
    so none is bounded.

    Args:
        request: The callback request, carrying the app's role binding and
            roster roles.
        settings: The deployment's frozen settings.
        card: The roster card being opened.
        asserted: The identity the validated ID token asserted.
        claims: The validated ID token's claims.

    Returns:
        The admission to mint.

    Raises:
        HTTPException: 403, audited under its own category, for every refusal.
    """
    shared = settings.shared(card)
    expected_subject = settings.oidc_subject(card)
    if shared:
        principals = settings.access(card)
        # Three authorities can open a shared card, and ALL THREE are asked
        # before any of them is acted on. Asking them in sequence and stopping
        # at the first yes would make which authority admitted a login — and
        # therefore what the session records about it — depend on the order
        # this code happens to ask in, and would hide the collisions below.
        #
        # The card's OWN user, first, because the owner is not a guest on
        # their own card: `self` among the principals says the rule shares the
        # terminal without handing it over, so `[self, domain:x]` keeps this
        # login working where `[domain:x]` alone deliberately does not.
        own_admitted = _own_admitted(settings, card, asserted)
        # The roster, second. This is the one deliberate exception to the
        # anti-lookup rule in the branch below, and the only principal that
        # needs one: `roster` admits ANY roster entry whose configured subject
        # the IdP asserted, so answering it means a reverse match over the
        # configured subjects — gated on the card naming that principal, and
        # living nowhere else in this service. Every entry is compared, each
        # in constant time, with no early break: stopping at the first hit
        # would let the comparison count say which entry matched and how early
        # it sits in the roster, and a subject two entries share must surface
        # as ambiguity rather than be resolved by declaration order. The
        # card's own subject, when it carries one, participates like every
        # other entry's. A card that does not name `roster` does not
        # reverse-match at all: naming identities or a domain instead is
        # exactly the statement that the roster is no longer what admits, and
        # a card that still reverse-matched would make `roster` an unremovable
        # member of every rule.
        matches = settings.subject_matches(asserted) if ACCESS_ROSTER in principals else ()
        # The `user:` principals covering that same identity, compared on the
        # same terms and under the same no-early-break discipline. They are
        # gathered here rather than left to `card_admits` because what is
        # being asked of them is not "does anything admit" but "does more than
        # one authority admit": an identity covered by a roster entry AND by a
        # named principal, or by two named principals that collide, is the
        # same class of configuration fault as two roster entries sharing a
        # subject. Resolving it would let declaration order decide what the
        # session records — an opener, or an admitted identity — and those two
        # are re-validated on different terms on every later request.
        named = tuple(
            member
            for member in sorted(principals)
            if member.startswith(ACCESS_USER_PREFIX)
            and same_identity(
                asserted, member[len(ACCESS_USER_PREFIX) :], claim=settings.oidc_claim
            )
        )
        # The rule, third and as one question: `card_admits` is the same
        # predicate `/verify` re-runs on every subrequest, so what admits a
        # login here is exactly what keeps admitting it afterwards.
        rule_admitted = settings.card_admits(card, asserted)

        if not own_admitted and not rule_admitted:
            # Nothing admits. The caller is told what the roster arm has
            # always told them, whichever principal was asked — a shared card
            # must not become an oracle for which identities, domains or
            # entries a deployment names — while the ledger carries the
            # category an operator can act on. A card that names nothing
            # beyond the roster (including one whose rule could not be read,
            # which names nothing at all) keeps the category it has always
            # been refused under; a card that named a principal and had it
            # cover nobody is the new finding.
            names_a_principal = any(
                member.startswith((ACCESS_USER_PREFIX, ACCESS_DOMAIN_PREFIX))
                for member in principals
            )
            logger.warning(
                "oidc callback refused for shared card %r: no principal of its access rule "
                "admits the asserted identity",
                card,
            )
            raise _refuse_login(
                card,
                reason=(
                    REASON_NO_COVERING_PRINCIPAL if names_a_principal else REASON_IDENTITY_MISMATCH
                ),
                message="this identity is not permitted for this user",
            )
        if len(matches) + len(named) > 1:
            # Refused under its own category so the ledger says what the
            # operator has to fix, and named without saying which authorities
            # collided: that is a claim value and a rule, and the operator has
            # both in their own configuration.
            logger.warning(
                "oidc callback refused for shared card %r: the asserted identity is admitted by "
                "more than one authority",
                card,
            )
            raise _refuse_login(
                card,
                reason=REASON_AMBIGUOUS_IDENTITY,
                message="this identity matches more than one rule",
            )
        if own_admitted or not matches:
            # The two arms whose grant comes from the token itself are subject
            # to the login-only checks; the roster arm is not, because there
            # the grant is a mapping an operator wrote rather than a claim the
            # provider vouches for. Asked once, here: these are the two things
            # a token says about itself that nothing downstream can re-ask,
            # and a token contradicting itself must not be what a rule is
            # evaluated against.
            admission = token_admissible(claims, identity_claim=settings.oidc_claim)
            if not admission.admissible:
                logger.warning(
                    "oidc callback refused for shared card %r: the token is not admissible (%s)",
                    card,
                    admission.reason,
                )
                raise _refuse_login(
                    card,
                    reason=admission.reason,
                    message="this identity is not permitted for this user",
                )

        # Precedence where more than one arm still stands: the owner is the
        # owner, then the roster entry that opened the card, then the rule.
        if own_admitted:
            # The own-card shape, minted inside the shared branch: no opener,
            # because nobody else opened this, and no admitted identity,
            # because the card's own mapping is what proved it — the same
            # session the non-shared path below produces. `or ""` is the type
            # checker's, not a fallback: `own_admitted` is false without a
            # mapped subject.
            opener_name = ""
            admitted_identity = ""
            proved_subject = expected_subject or ""
            if not is_header_safe(proved_subject):
                # The own-card branch refuses an uncarryable mapping before
                # the token exchange, but those gates are the own-card path's
                # alone — a shared card's own mapping decides nothing until
                # this point, so the check belongs here too. Same category as
                # the roster arm's: what cannot be carried is a mapping an
                # operator wrote, not the identity the provider asserted.
                logger.warning(
                    "oidc callback refused for shared card %r: the matched identity cannot be "
                    "carried in an identity header",
                    card,
                )
                raise _refuse_login(
                    card,
                    reason=REASON_NON_ASCII_SUBJECT,
                    message="the matched identity cannot be carried",
                )
        elif matches:
            opener_name, matched_subject = matches[0]
            admitted_identity = ""
            proved_subject = matched_subject
            if not is_header_safe(matched_subject):
                # The own-card path refuses this before the token exchange;
                # here the entry it belongs to is only known now, so it is
                # refused post-match — and refused HERE rather than left to
                # `with_user`, whose ValueError would surface as a 500 on what
                # is a denial.
                logger.warning(
                    "oidc callback refused for shared card %r: the matched identity cannot be "
                    "carried in an identity header",
                    card,
                )
                raise _refuse_login(
                    card,
                    reason=REASON_NON_ASCII_SUBJECT,
                    message="the matched identity cannot be carried",
                )
        else:
            opener_name = ""
            admitted_identity = asserted
            proved_subject = asserted
            if not is_header_safe(asserted):
                # The rule admits this login, and the identity it admits is
                # the one the session has to carry — there is no configured
                # spelling to fall back on, as the roster arm has. Refused
                # here for the same reason that arm refuses post-match:
                # `with_user` would raise a ValueError, and a 500 is the wrong
                # answer to a denial. The caller is told what every other rule
                # refusal tells them, though: a body saying the identity could
                # not be CARRIED would confirm that the rule COVERED it, which
                # is exactly what a shared card must not answer. The log line
                # and the ledger category keep the distinction.
                logger.warning(
                    "oidc callback refused for shared card %r: the admitted identity cannot be "
                    "carried in an identity header",
                    card,
                )
                raise _refuse_login(
                    card,
                    reason=REASON_UNSAFE_ASSERTED_IDENTITY,
                    message="this identity is not permitted for this user",
                )

        # The claims binding is not consulted on a shared card: the card's
        # role rides the card, so a person the binding would refuse for their
        # own card can still open a shared one. Membership gating and shared
        # cards do not compose — the binding answers "which role is THIS
        # person's terminal built as", and a shared card's terminal is only
        # ever its own. `claim_roles=frozenset()` is the matrix's binds-no-roles
        # row, which grants the card's roster role with source `roster`.
        try:
            grant = recheck_login(
                method=settings.method,
                user=card,
                roster_roles=roster_roles(request),
                # The matched entry's configured spelling on the roster arm,
                # and the asserted value itself where a rule admitted it:
                # there the deployment named a principal rather than an
                # identity, so the provider's spelling is the only one there is.
                asserted_subject=proved_subject,
                claim_roles=frozenset(),
            )
        except RecheckRefused as refused:
            logger.warning("oidc callback refused for %r: %s", card, refused.reason)
            raise _refuse_login(card, reason=refused.reason, message=refused.message) from None
        # Only where there is an opener to name. A rule-admitted login has
        # none, and `opener=` with nothing after it would put an empty value in
        # a field that carries identifiers — the asserted identity that WOULD
        # go there is a claim value, which the ledger does not take.
        return CardAdmission(
            card=card,
            grant=grant,
            opener=opener_name,
            admitted_identity=admitted_identity,
            detail=f"opener={opener_name}" if opener_name else None,
        )

    if expected_subject is not None and not is_header_safe(expected_subject):
        # The card path refuses this before the token exchange, under a ledger
        # bound, so this copy is unreachable there. The card-less path has no
        # pre-exchange gate, and without this `with_user` would turn an
        # uncarryable mapping into a 500 on what is a denial.
        logger.warning(
            "oidc callback refused for %r: the mapped identity cannot be carried in an "
            "identity header",
            card,
        )
        raise _refuse_login(
            card,
            reason=REASON_NON_ASCII_SUBJECT,
            message="this user's mapped identity cannot be carried",
        )

    # `expected_subject is None` was refused before the exchange on the card
    # path; the re-check here is for the type checker, and on the card-less
    # path such a card is never a candidate.
    if expected_subject is None or not same_identity(
        asserted, expected_subject, claim=settings.oidc_claim
    ):
        # No search of the roster for a user this identity *would* match:
        # on an own card, the clicked card is the only user this login can
        # unlock, so the asserted identity is compared against that user's
        # mapped subject and nothing else. The deliberate exceptions are the
        # shared branch above — a reverse match over the configured subjects,
        # gated on `settings.shared`, with ambiguity refused — and the
        # card-less entry, gated on the pending flow naming no card.
        logger.warning(
            "oidc callback refused for %r: the asserted identity is mapped to a different "
            "user or to none",
            card,
        )
        raise _refuse_login(
            card,
            reason=REASON_IDENTITY_MISMATCH,
            message="this identity is not permitted for this user",
        )

    # Identity first, privilege second, and both from the same validated
    # token: the role question is only worth asking about a login that
    # already proved it is the user whose card was clicked.
    claim_roles = _mapped_roles(request, user=card, claims=claims)

    # The same matrix the password path is held to, asked the same way and
    # before anything is minted. `expected_subject` and `claim_roles` are
    # what this method is *allowed* to supply; a deployment that binds no
    # roles supplies the empty set, which is an answer, and the re-check
    # refuses a caller that supplies neither. The session carries the
    # card's role where the token maps to it.
    try:
        grant = recheck_login(
            method=settings.method,
            user=card,
            roster_roles=roster_roles(request),
            asserted_subject=expected_subject,
            claim_roles=claim_roles,
        )
    except RecheckRefused as refused:
        logger.warning("oidc callback refused for %r: %s", card, refused.reason)
        raise _refuse_login(
            card,
            reason=refused.reason,
            message=refused.message,
            detail=_mapped_roles_detail(claim_roles),
        ) from None
    # A token that mapped to several roles names them, on success as on
    # refusal; the shared branch never reads the claims, so the two details
    # never coexist.
    return CardAdmission(
        card=card,
        grant=grant,
        opener="",
        admitted_identity="",
        detail=_mapped_roles_detail(claim_roles),
    )


def _own_admitted(settings: AuthSettings, card: str, asserted: str) -> bool:
    """Whether ``asserted`` is ``card``'s own mapped identity and ``self`` admits it.

    The shared branch's first authority, named once so the card-less
    candidate test asks exactly the question the callback asks.
    """
    expected_subject = settings.oidc_subject(card)
    return (
        settings.owner_admitted(card)
        and expected_subject is not None
        and same_identity(asserted, expected_subject, claim=settings.oidc_claim)
    )


def _is_own_identity(settings: AuthSettings, card: str, asserted: str) -> bool:
    """Whether ``asserted`` is the identity ``card``'s roster entry is mapped to."""
    expected_subject = settings.oidc_subject(card)
    return expected_subject is not None and same_identity(
        asserted, expected_subject, claim=settings.oidc_claim
    )


def _own_terminal_candidates(settings: AuthSettings, asserted: str) -> tuple[str, ...]:
    """Every card something admits ``asserted`` to, in roster order.

    Defined by the two expressions that decide "nothing admits" in
    :func:`_card_admission`: an unshared card is a candidate when its own
    mapped identity is ``asserted``, and a shared card when its own user is
    admitted (:func:`_own_admitted`) or its rule admits the identity
    (:meth:`~osprey.services.auth_sidecar.app.AuthSettings.card_admits`). A
    card that is not a candidate is exactly one the card login would refuse as
    ``identity_mismatch`` or ``no_covering_principal``; the card-less path
    files nothing for it, because not being admitted to someone else's card is
    the normal case.

    Every card is evaluated, and both of a shared card's terms, with no early
    break, for the reason :meth:`~osprey.services.auth_sidecar.app.AuthSettings.card_admits`
    gives.

    Args:
        settings: The deployment's frozen settings.
        asserted: The identity the validated ID token asserted.

    Returns:
        The candidate cards.
    """
    candidates: list[str] = []
    for card in settings.users:
        if settings.shared(card):
            own_admitted = _own_admitted(settings, card, asserted)
            rule_admitted = settings.card_admits(card, asserted)
            admitted = own_admitted or rule_admitted
        else:
            admitted = _is_own_identity(settings, card, asserted)
        if admitted:
            candidates.append(card)
    return tuple(candidates)


def _mint(
    request: Request, settings: AuthSettings, admissions: Sequence[CardAdmission]
) -> SessionState:
    """The browser's session with one entry minted per admission.

    Args:
        request: The callback request, carrying the browser's session cookie.
        settings: The deployment's frozen settings.
        admissions: The cards to unlock.

    Returns:
        The session to issue.
    """
    codec = get_session_codec(request)
    now = codec.now()
    session = _current_session(request)
    for admission in admissions:
        grant = admission.grant
        # No generation tag: that is the password mode's rotation signal, computed
        # from a stored hash which OIDC has none of. An OIDC entry is bounded by its
        # expiry and by logout alone. It carries the asserted subject instead — an
        # opaque account identifier, not a credential — so a later verify subrequest
        # can name which provider account is behind this unlocked user without
        # re-contacting the IdP. `grant.subject` and `asserted` name the same
        # identity here (the constant-time check above just proved it, against the
        # clicked card's own mapping or against the matched entry's on a shared
        # card) — the same bytes, or under an `email` claim the same mailbox in
        # whatever case the provider chose to spell it; the configured value is
        # stored so the cookie carries the deployment's own canonical spelling.
        session = session.with_user(
            admission.card,
            expires_at=now + settings.session_lifetime,
            generation_tag="",
            oidc_subject=grant.subject,
            # The roster entry whose mapped identity opened a shared card — the
            # card itself when its own subject matched — and `""` on an own card,
            # exactly as the password path sets it. Verify re-validates it per
            # request; under OIDC the subject header still names the provider
            # account (`oidc_subject`), so the opener is the session's record of
            # WHICH roster entry that account was matched to.
            opener=admission.opener,
            # The identity a `user:`/`domain:` principal admitted, and `""` on
            # every other login — an own card, or a shared one a roster entry
            # opened, where the opener already says by what authority. It is the
            # ASSERTED value, not a configured one: no roster mapping was
            # consulted to admit it, so nothing else records who is behind this
            # session, and verify re-runs the rule against it on every subrequest.
            admitted_identity=admission.admitted_identity,
            # The matrix's answer, not this route's. Where this deployment binds
            # claims it is the card's role when the token maps to it, or the
            # claim's one role on an entry naming none; where it binds none, the
            # roster's own. Empty means "no privileges" — the deny-safe value, which
            # verify turns into an omitted role header rather than a default
            # privilege.
            # Every other outcome refused the login above, so `with_user` can only
            # be reached with a role it can carry. The source comes from the same
            # grant, naming which of those two authorities the role is: the claim
            # where one decided it, the roster where none was asked.
            role=grant.role,
            role_source=grant.role_source,
        )
    return session


def _record_success(settings: AuthSettings, admission: CardAdmission) -> None:
    """Log and file one successful login for ``admission``'s card."""
    # The subject is a claim value, but an opaque account identifier rather than
    # a credential (the cookie already carries it, signed not encrypted), so it
    # is recorded on this success line. `%r` quotes it, so a value carrying a
    # newline cannot forge a second log line.
    logger.info("oidc login succeeded for %r (subject %r)", admission.card, admission.grant.subject)
    # The counterpart of `_refuse_login`: the same seam, one record, the roster
    # user as the subject. The asserted subject stays out of it — it is a claim
    # value, and the record names the roster user the login unlocked. A shared
    # card additionally names its opener in `detail`: a roster name, not a
    # claim value, and the one fact "who is in this deployment" needs on a
    # card the whole roster can open. An own-card login whose token mapped to
    # several roles names them there instead.
    audit.record_login_success(
        user=admission.card,
        method=settings.method,
        role=admission.grant.role,
        detail=admission.detail,
    )


@router.get(CALLBACK_PATH)
async def oidc_callback(request: Request) -> Response:
    """Finish the handshake and unlock the user whose card was clicked.

    A handshake started at :data:`ENTRY_PATH` named no card; it finishes on the
    card-less path, which unlocks every card the identity is admitted to.

    Args:
        request: The inbound request, carrying the IdP's ``code`` and ``state``.

    Returns:
        A redirect to the validated return-to, carrying the re-issued auth
        session cookie. On the card-less path: a redirect to the one opened
        terminal, the list page when several opened, or the ``none`` page with
        403 when no card admits the identity.

    Raises:
        HTTPException: 404 outside OIDC mode; 400 when no handshake is in flight
            for this browser, when the returned ``state`` does not match the one
            that started it, or when the IdP reports an error; 403 when the
            clicked user has no mapped identity, when that identity cannot be
            carried in an identity header, when the asserted identity is not the
            one mapped to the clicked user (on a shared card: matches no roster
            entry, more than one, or one whose identity cannot be carried), or
            when a bound role cannot be
            resolved to exactly one carryable role; 502 when the IdP is
            unreachable or its response does not validate. Every 403 is recorded
            under its own audited category.
    """
    settings = get_settings(request)
    _require_oidc_mode(settings)

    # Popped before anything is validated, so a callback that fails any check
    # below still consumes the pending flow. The trade is deliberate: it costs a
    # cancelled login (any page that can reach this URL can make the operator
    # click their card again), and it buys a handshake that cannot be replayed,
    # probed repeatedly, or left half-open in the cookie. A login is cheap to
    # restart; a reusable one is not cheap to hold.
    pending = request.session.pop(PENDING_FLOW_SESSION_KEY, None)
    if (
        not isinstance(pending, dict)
        or not pending.get("state")
        or not (pending.get("user") or pending.get(PENDING_OWN_TERMINAL) is True)
    ):
        logger.warning("oidc callback rejected: no login is in flight for this browser")
        raise HTTPException(status_code=400, detail="no login is in progress")

    # Checked here as well as inside Authlib, and against our own record of the
    # state: Authlib proves the callback belongs to a handshake this browser
    # started, while this proves it belongs to the handshake that carried this
    # user. Without it a browser holding two half-finished flows could complete
    # one of them under the other's username.
    returned_state = request.query_params.get("state") or ""
    if not same_value(str(pending["state"]), returned_state):
        logger.warning("oidc callback rejected: returned state does not match the login in flight")
        raise HTTPException(status_code=400, detail="login state mismatch")

    if not pending.get("user"):
        return await _own_terminal_callback(request, settings, pending.get("next"))

    user = str(pending["user"])
    # A shared card's own mapping decides nothing — not even whether it has
    # one. Which entry's identity opened it is settled AFTER the token
    # exchange, by the reverse match below, so both pre-exchange gates on
    # `expected_subject` are the own-card path's alone.
    shared = settings.shared(user)
    expected_subject = settings.oidc_subject(user)
    if not shared:
        if expected_subject is None:
            # Unreachable through the login route, which refuses first;
            # re-checked because this is the decision that must never fall
            # through to "some other user's subject matched".
            logger.warning(
                "oidc callback refused for %r: no IdP identity is mapped to that user", user
            )
            raise _refuse_login(
                user,
                reason=REASON_UNMAPPED_USER,
                message="this user has no mapped identity provider",
                # Pre-exchange, and the state cookie that gets here is minted
                # by a free GET — two requests per record without the bound.
                bound=_ledger_bound(request),
            )

        if not is_header_safe(expected_subject):
            # The mapped identity has to reach the terminal as an
            # `X-Osprey-Auth-Subject` header, which is latin-1 on the wire and
            # ASCII by this deployment's stricter rule. A subject that cannot
            # make that trip is refused *here*, before the token exchange: the
            # login could only have ended in a mangled identity or a dropped
            # header, and a login that silently grants less identity than it
            # says is worse than one that does not happen. An OIDC `sub` is
            # ASCII by specification, so this is a configuration fault — the
            # deployment mapped a claim spelling the boundary cannot carry —
            # and the audited category says exactly that. The value itself
            # stays out of both the record and the log line; the operator has
            # it in their own config.
            logger.warning(
                "oidc callback refused for %r: the mapped identity cannot be carried in an "
                "identity header",
                user,
            )
            raise _refuse_login(
                user,
                reason=REASON_NON_ASCII_SUBJECT,
                message="this user's mapped identity cannot be carried",
                # Pre-exchange, same bound as the refusal above.
                bound=_ledger_bound(request),
            )

    claims, asserted = await _validated_claims(request, settings, subject=user)
    admission = _card_admission(request, settings, card=user, asserted=asserted, claims=claims)
    session = _mint(request, settings, (admission,))

    response = RedirectResponse(
        safe_return_to(
            pending.get("next"),
            user,
            flow="oidc login",
            history_origin=settings.history_origin,
        ),
        status_code=303,
    )
    response.set_cookie(
        SESSION_COOKIE_NAME,
        get_session_codec(request).encode(session),
        httponly=True,
        samesite="lax",
        secure=settings.tls_enabled,
        # Not the state cookie's "/auth": this one has to reach the terminals it
        # authorises, whose verify subrequest nginx issues from "/u/<user>/".
        path="/",
    )
    _record_success(settings, admission)
    return response


async def _own_terminal_callback(
    request: Request, settings: AuthSettings, pending_next: object = None
) -> Response:
    """Finish a card-less handshake: unlock every card the identity is admitted to.

    Both branches also mint a ``reader:<name>`` entry for every configured
    reader whose identity the token asserts — beside any card admissions, since
    a reader whom a ``domain:`` rule also admits is still a reader. A reader
    with no card is no refusal: the browser goes to ``pending_next``, which
    names the history page it came from.

    Each candidate goes through :func:`_card_admission`, the card login's own
    decision. A refusal there is already filed under its own category and drops
    that card only — the card login would answer 403 for that card and nothing
    else. No survivor is the ``no_card`` refusal.

    Args:
        request: The callback request.
        settings: The deployment's frozen settings.
        pending_next: The return-to the pending flow carried, re-validated here.

    Returns:
        A redirect to the return-to when there is one, else to the one opened
        terminal (or the history page for a reader alone), the list page when
        several opened, or the ``none`` page with 403.

    Raises:
        HTTPException: The token-exchange refusals of :func:`_validated_claims`,
            filed under :data:`~.audit.SIGN_IN_SUBJECT`.
    """
    claims, asserted = await _validated_claims(request, settings, subject=audit.SIGN_IN_SUBJECT)

    admissions: list[CardAdmission] = []
    for card in _own_terminal_candidates(settings, asserted):
        try:
            admissions.append(
                _card_admission(request, settings, card=card, asserted=asserted, claims=claims)
            )
        except HTTPException:
            # Already filed by `_refuse_login` under the card's own category.
            continue

    readers = matching_readers(settings, asserted)
    target = card_less_next(pending_next, settings)

    if not admissions and not readers:
        return refuse_no_card(request, subject=audit.SIGN_IN_SUBJECT)

    # Own cards first: a card is the person's own when its roster entry is
    # mapped to the asserted identity; a rule-admitted or roster-opened card
    # of somebody else is listed as shared.
    opened = sorted(
        (
            (admission, _is_own_identity(settings, admission.card, asserted))
            for admission in admissions
        ),
        key=lambda pair: not pair[1],
    )
    session = _mint(request, settings, [admission for admission, _ in opened])
    session = _mint_readers(request, settings, session, readers)
    codec = get_session_codec(request)
    response: Response
    if not opened:
        # A reader and nothing else: there is no terminal to send them to, so
        # the sign-in returns where it was asked to, and to the history page
        # when it was asked nowhere.
        response = RedirectResponse(
            next_within(target, ()) or f"{settings.history_origin}/history/", status_code=303
        )
        response.headers["Cache-Control"] = "no-store"
        response.set_cookie(
            SESSION_COOKIE_NAME,
            codec.encode(session),
            httponly=True,
            samesite="lax",
            secure=settings.tls_enabled,
            path="/",
        )
    else:
        response = opened_response(
            request,
            settings,
            codec,
            session,
            tuple(OpenedCard(name=admission.card, own=own) for admission, own in opened),
            target,
        )
    for admission, _ in opened:
        _record_success(settings, admission)
    for name in readers:
        logger.info("oidc sign-in admitted reader %r", name)
        audit.record_login_success(
            user=f"{READER_ENTRY_PREFIX}{name}", method=settings.method, role=""
        )
    return response


def matching_readers(settings: AuthSettings, asserted: str) -> tuple[str, ...]:
    """Every configured reader whose IdP identity ``asserted`` is, in config order.

    A reader entry is minted from this match and from nothing else, which is
    why ``/verify-history`` re-asks it against the reader's current subject on
    every request. Every reader is compared, in constant time, with no early
    break, for the reason
    :meth:`~osprey.services.auth_sidecar.app.AuthSettings.subject_matches` gives.
    """
    matched = [
        (name, same_identity(asserted, configured, claim=settings.oidc_claim))
        for name, configured in ((name, settings.reader_subject(name)) for name in settings.readers)
        if configured
    ]
    return tuple(name for name, matches in matched if matches and is_header_safe(name))


def _mint_readers(
    request: Request, settings: AuthSettings, session: SessionState, readers: Sequence[str]
) -> SessionState:
    """``session`` with one ``reader:<name>`` entry minted per matched reader.

    The entry stores the reader's configured identity, as a roster entry stores
    its configured subject: the deployment's own spelling of who signed in.
    """
    now = get_session_codec(request).now()
    for name in readers:
        configured = settings.reader_subject(name) or ""
        session = session.with_user(
            f"{READER_ENTRY_PREFIX}{name}",
            expires_at=now + settings.session_lifetime,
            oidc_subject=configured if is_header_safe(configured) else "",
        )
    return session
