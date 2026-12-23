"""The audit-and-roles feature must be INVISIBLE to a deployment that asked for
neither authentication nor roles — except for the audit trail itself.

This is the line-level pin behind that promise (PROPOSAL success criterion SC6),
and it is also what makes ``auth.method: token`` the default rather than a new
posture nobody has run. ``token`` carries what ``auth.method: none`` used to
mean — a per-user ``?token=`` magic link, no sidecar, no injected secret — and
it is what an absent ``auth:`` block renders. The frozen golden below is that
posture's output, copied out of a commit that predates the four-method scheme,
so "``token`` is today's shipped behaviour under a new name" is a claim these
tests check byte by byte rather than a claim the PROPOSAL merely makes. That is
the argument for defaulting to it: writing no ``auth:`` block gets a facility
the one posture whose bytes have been pinned all along.

``none`` now means *open* — navigation-only, nginx injects each user's terminal
secret — and renders something deliberately different. Nothing in this module
describes ``none``; its render is pinned by ``test_nginx_auth_surface.py``.

So: a facility whose ``modules.web_terminals`` declares ``auth.method: token``
(or no ``auth:`` block at all) and no ``authorization:`` block must render
byte-for-byte what it rendered before this feature, with exactly twelve
exceptions:

  1. **the identity emitter** — ``OSPREY_AUDIT_IDENTITY``, which names the
     per-identity spool and state binds (exception 13) and is unconditional
     by design: a deployment with no login wall still
     records what its agents did, and a posture that only writes a trail when
     someone opted into logins would have the trail missing exactly where it is
     least supervised.
  2. **the identity-header clears** — ``proxy_set_header X-Osprey-Auth-Account
     ""``/``X-Osprey-Auth-Subject ""``/``X-Osprey-Auth-Role ""``/
     ``X-Osprey-Auth-Role-Source ""`` in every proxying location. Under
     ``token`` there is no sidecar to answer for an account or a subject, so
     nginx must claim all four names anyway: a location that names none of them
     would hand a client's own ``X-Osprey-Auth-Subject: root`` straight to a
     terminal container, which reads that header to learn who is on the other
     end.
  3. **the terminal session lifetime** — ``OSPREY_TERMINAL_SESSION_LIFETIME``
     on every per-user container. ``token`` mints a session cookie of its own
     (the ``?token=`` exchange trades the magic link for one), so the setting
     that governs how long it lives is not an authentication feature this
     posture opted out of; it is the posture's own cookie. It rides in the
     environment because the render's ``config.yml`` is baked into the image
     at build time, and an operator who edits ``auth.session_lifetime`` and
     re-renders would otherwise see nothing change. The value emitted here is
     the default an absent ``auth:`` block already resolved to, so nothing
     about a baseline deployment's behaviour moves.
  4. **the landing page's token-login badge** — a chip and one hint line on
     every user card, naming ``osprey users login-url <name>``. This is the one
     exception that changes what an operator SEES, and it is here because under
     ``token`` the page was making a claim it could not keep: every card looked
     like a door you could walk through, when every one of them needs a URL that
     is minted by a verb nobody guesses and appears nowhere on the page. The
     posture did not move — nginx vouches for nobody under ``token`` before and
     after — only the page's honesty about it. The cards keep their hrefs (the
     ``?token=`` exchange leaves a session cookie, so the link is a real return
     path), so nothing about navigation changes either. Under ``password``, the
     posture whose cards this baseline does not cover, no card carries the
     marks; ``test_landing_token_badge.py`` pins that split.
  5. **the control-context emitter and bind** — ``OSPREY_CONTROL_CONTEXT_DIR``
     and the per-identity ``./var/agent_data/control_target/<identity>`` bind on
     every per-user container. These are the writer half of the narrowing
     record: the terminal writes where its own operator has pointed themselves,
     and the services that judge that operator's writes read the same tree
     read-only. Like the audit pair above they are unconditional, and for the
     same reason — a deployment with no login wall still has an operator who can
     narrow themselves to one machine, and a record that appeared only once
     someone opted into logins would be missing exactly where nobody is
     watching. Neither line names an account, a role or a claim: the identity
     they address is the roster name this render already spells in
     ``OSPREY_AUDIT_IDENTITY``.
  6. **the one-origin rule** — the content server's ``server_name`` names the
     host of the deployment's origin instead of ``_``, and one more server, the
     ``default_server`` on the same listener, answers every other name with a
     ``301`` to that origin. The terminals accept actions only from the one
     origin, so a page served under another name would load and then refuse
     every write. It is a perimeter rule that renders the same under every
     method, carries no account, role or claim, and names only the host
     ``deploy.fqdn`` already sets.
  7. **the simulator log emitter and bind** — ``OSPREY_SIMULATOR_LOG_DIR`` and
     the ``./var/simulator`` bind on every per-user container whenever a
     simulated target is configured. The composite running in the terminal
     appends its model logs there; nothing about it depends on a login.
  8. **the guarded-run emitter and bind** — ``OSPREY_GUARDED_RUN_DIR`` and
     the ``./var/guarded_run`` bind on every per-user container. A guarded run keeps its per-target lock
     there, shared with every other container that runs the agent; nothing
     about it depends on a login.
  8b. **the saved-value-set emitter and bind** — ``OSPREY_CANOPY_VALUE_SETS_DIR``
     and the ``./var/canopy_value_sets`` bind on every per-user container. A
     screen's saved values are kept there per control target and shared by
     every terminal; nothing about it depends on a login.
  8a. **the write-authorization binds** — ``OSPREY_WRITE_REQUESTS_DIR`` with the
     read-only ``./var/write_ledger/requests`` bind, and
     ``OSPREY_WRITE_LEDGER_VIEW_DIR`` with the read-only ``./var/write_ledger``
     bind, on every per-user container. The approve card reads programs'
     requests, and the chip their self-issued grants and ledgers; nothing about
     it depends on a login.
  8c. **the settings-change request store** — ``OSPREY_SETTINGS_CHANGES_DIR``,
     ``OSPREY_SETTINGS_ADMINS`` and the login's own ``changes/<login>``
     (read-write) and ``decisions/<login>`` (read-only) binds of
     ``./var/settings_changes`` on every per-user container. Named from the
     login only; an admin's wider binds come from its access level, not from
     an account or claim.
  9. **the render badge** — every user card names the render it runs, here
     the default tier every roster states. It names the image's project
     tier, carries no account, role or claim, and renders the same under
     every method.
  10. **the terminal-starting page** — ``error_page 502`` in every proxying
      location, sending nginx's OWN 502 (nothing listening behind the terminal
      yet) to one named location that answers with a self-reloading 503 page.
      A terminal's app listens tens of seconds after its container starts, and
      a browser left open across a restart meets that gap as a bare 502 that
      reads as a broken deployment. It renders the same under every method,
      reaches no status the app itself returns (``proxy_intercept_errors`` stays
      off), and carries no account, role or claim.
  11. **no new privileges** — ``security_opt: ["no-new-privileges:true"]`` on
      nginx and every per-user container, so no process in them gains a
      privilege through a setuid binary. It renders the same under every
      method and carries no account, role or claim.
  12. **the tab icon** — one ``<link rel="icon">`` in the landing page's head,
      the OSPREY mark inlined as a data URI, so the page's tab is not blank.
      It renders the same under every method and carries no account, role or
      claim.
  17. **the page-ready mark** — ``data-page-ready="true"`` on the landing
      page's ``<html>``, the mark every page OSPREY serves sets once it can be
      driven; the landing page runs no script, so it is in the markup. It is
      the one landing line reworded rather than added, renders the same under
      every method and carries no account, role or claim.
  18. **the kept upstream connections** — one ``upstream`` block per terminal
      with ``keepalive``, which each terminal's ``proxy_pass`` now names in
      place of the address the block holds, and an empty ``Connection`` header
      in place of ``close`` on a request that is no websocket handshake. nginx
      reaches the same address with the same requests; it only stops opening a
      connection for each one. It renders the same under every method and
      carries no account, role or claim.
  19. **the signed-in person** — ``OSPREY_TERMINAL_PERSON`` on every person's
      container: the roster ``display_name``, else the login name, which the
      session is told at start. It renders the same under every method and
      carries no account, role or claim.

Everything else — every volume, header, ``location`` block, comment and blank
line, and every port *site* (see the mask below) — must be untouched, with one
REPLACEMENT the feature makes rather than an addition: the interim per-user audit
bind the baseline already carries
(``./var/audit/<user>`` mounted at the container's audit ROOT, shipped for the
executor's old refusal ledger) is gone; the identity-addressed spool and state
binds (exception 13) carry the trail now. The
old line and its two comment lines are the only pre-feature lines that may
disappear, and they are allowlisted below by exact spelling.

**The baseline is frozen, not regenerated.** ``golden/pre_audit_roles/`` holds
the three artifacts as ``render_web_terminals(EXAMPLE_CONFIG)`` produced them
*before* the audit-and-roles work, copied out of the commit that preceded it.
Unlike ``golden/`` proper (see ``test_golden_render.py``, which tracks today's
output and is re-generated with every deliberate template change), this
directory is a historical record and must NEVER be refreshed from the current
renderer — doing so would delete the very thing being compared against, turn
this module into a test that passes unconditionally, and destroy the evidence
that ``token`` reproduces the old ``none``.
``test_the_frozen_baseline_really_predates_the_feature`` exists to make that
mistake fail loudly rather than silently.

**Ports are masked, not pinned.** The baseline was frozen when every host port
was an authored literal — nginx on 9080, alice's terminal on 9100. Today they
come from the port layout, so this same posture renders the same artifacts on
different numbers: 10000 and 10100 at the default ``deployment.port_base``, and
different numbers again at every other base. Comparing raw bytes would report
the whole port table as a difference and drown the question SC6 actually asks.
So both sides go through :func:`_mask_ports` first, which replaces the number at
every *structural* port site with ``<port>``:

  * an nginx ``listen`` directive, in both its ``9080`` and ``[::]:9080`` forms;
  * the ``host:port`` authority of any URL — ``proxy_pass``, the healthcheck
    ``curl``, ``OSPREY_TERMINAL_LANDING_URL``, the external origin;
  * an ``OSPREY_…_PORT=`` emitter in the compose environment;
  * a compose publish pair (``- "9080:9080"``), which this host-network render
    does not emit today but a bridge-mode topology would;
  * the port inside the ``osprey_terminal_session_<port>`` cookie name and the
    ``$cookie_…`` variable that reads it back.

The mask keys on shape, never on a list of numbers, so it holds at any
``port_base`` and needs no edit when the layout moves. What survives it is what
SC6 is about: which directives, mounts, headers and ``location`` blocks a
``token`` render emits. The numbers themselves are pinned elsewhere — by
``test_golden_render.py`` for today's output and ``test_ports.py`` for the
layout — which is where a wrong port belongs as a failure.

A mask over the numbers would also mask a *refreshed* baseline's numbers, so
``test_the_frozen_baseline_really_predates_the_feature`` reads them back
unmasked: the frozen copy must still spell ports the layout cannot produce for
this config, which is exactly what a copy regenerated from today's renderer
could not do.

**Notice prose is masked, not pinned**, for the same reason and on the same
terms. The landing page renders each notice as a ``<details>`` section whose
``<div class="landing-notice-body">`` holds the notice document turned into
HTML. That prose is framework-shipped safety copy: no auth posture decides a
word of it, it is written for operators rather than emitted by a template
branch, and it is edited whenever the advice improves. Pinning it here would
make every copy edit read as an SC6 violation and would say nothing about
authentication. So both sides go through :func:`_mask_notice_bodies` too, which
replaces the interior of each notice body with ``<notice body>`` and leaves the
delimiters — and therefore the section's presence, count and ordering — in the
diff.

What that mask does NOT cover is everything SC6 is about. The ``<details>``
wrapper, the ``id``, the ``<summary>`` label, every user card, badge, form,
role and claim on the page sits outside a notice body and is still compared
line for line; ``test_no_authorization_vocabulary_reaches_a_roles_off_render``
reads the artifacts *unmasked*, so authorization vocabulary inside a notice
body fails there. And a mask that stopped matching would hide the bodies'
disappearance, so
``test_the_frozen_baseline_really_predates_the_feature`` counts them on both
sides.

**The front proxy's image tag is masked too.** The baseline was frozen against
one nginx release, and the front proxy tracks the supported mainline, so the
``image:`` line moves for reasons SC6 has no opinion about. :func:`_mask_image_tag`
blanks the tag on both sides; the image NAME still compares byte for byte, and the
tag itself is pinned by ``test_golden_render.py`` for today's output and by the
renderer's own default. ``_assert_the_frozen_image_tag_predates_the_current_default``
reads it back unmasked, on the same argument the ports use.


**When a hunk here fails**, the question is not "how do I widen the allowlist".
It is: does the new line belong in a ``token``, roles-off render at all? If it
carries authorization, a role, a claim or a login, the answer is no and the
template is wrong. If it is an injected terminal secret, the ``none`` work has
leaked into ``token`` and the fix is in the template's predicate, not here. If
it is a genuine further exception to SC6, add it to the allowlist below, extend
the enumeration above, *and* say so in the PROPOSAL — SC6 is a promise to
operators who never asked for any of this, and it is worth exactly as much as
the list.
"""

from __future__ import annotations

import copy
import difflib
import re
from collections import Counter
from pathlib import Path

import pytest
import yaml

from osprey.deployment.upstream_images import UPSTREAM_IMAGES
from osprey.deployment.web_terminals.render import render_web_terminals
from osprey.interfaces.design_system.favicon import favicon_data_uri
from osprey.port_layout import default_port, resolve_port_base
from osprey.services.auth_sidecar.app import ENV_ROSTER_ACCESS_PREFIX
from osprey.services.auth_sidecar.routes.recheck import ENV_ROSTER_ROLE_PREFIX

from .test_golden_render import EXAMPLE_CONFIG, FACILITY_NAME, _rendered_repo_id

_BASELINE_DIR = Path(__file__).parent / "golden" / "pre_audit_roles"

#: baseline filename -> the `render_web_terminals()` artifact key it froze.
_ARTIFACTS = {
    "docker-compose.web.yml": "docker-compose.web.yml",
    "nginx.conf": "nginx/nginx.conf",
    "landing.html": "nginx/landing.html",
}

#: Same per-checkout sentinel `test_golden_render.py` uses: the
#: `com.osprey.repo-id` label hashes the resolved deployment path, so it cannot
#: be committed literally.
_REPO_ID_SENTINEL = "@REPO_ID@"

# --- The port mask -----------------------------------------------------------
# See "Ports are masked, not pinned" in the module docstring. Every pattern
# carries exactly one group named `port`, and only that group's span is
# replaced, so a host or a path that happens to hold the same digits is left
# alone.

#: What a masked port reads as. Deliberately not a number, so a site the mask
#: reaches can never compare equal to a site it missed.
_PORT_MASK = "<port>"

#: The structural port sites, across the two dialects the baseline covers.
_PORT_SITES: tuple[re.Pattern[str], ...] = (
    # `listen 9080;` and `listen [::]:9080;`
    re.compile(r"listen\s+(?:\[::\]:)?(?P<port>\d+)"),
    # The authority of any URL: `proxy_pass http://127.0.0.1:9100/`, the
    # healthcheck `curl`, `OSPREY_TERMINAL_LANDING_URL`, the external origin.
    # Anchored on `://` so the registry reference `git.dls.example.org:5050/…`
    # — a port the layout does not own, and one this pin should keep watching
    # byte for byte — is not a site.
    re.compile(r'://[^\s/:"]+:(?P<port>\d+)'),
    # `- OSPREY_TERMINAL_WEB_PORT=9100`, and the panel emitters beside it.
    re.compile(r"_PORT=(?P<port>\d+)"),
    # A compose publish pair, `- "9080:9080"`. This render is host-network and
    # emits none; a bridge-mode topology would, and the host half is the one
    # `port_base` moves.
    re.compile(r'^\s*-\s*"?(?P<port>\d+):\d+"?\s*$', re.MULTILINE),
    # `osprey_terminal_session_9100` — the cookie name nginx sets and the
    # `$cookie_osprey_terminal_session_9100` variable that reads it back.
    re.compile(r"osprey_terminal_session_(?P<port>\d+)"),
    # `server 127.0.0.1:9100;` — the address inside a terminal's `upstream`
    # block (exception 18), the port `proxy_pass` used to spell itself.
    re.compile(r"^\s*server\s+[^\s:;]+:(?P<port>\d+);", re.MULTILINE),
)


def _mask_one(match: re.Match[str]) -> str:
    """Replace just the ``port`` group inside one matched site.

    Args:
        match: A match of one of :data:`_PORT_SITES`.

    Returns:
        The matched text with the ``port`` group's digits replaced by
        :data:`_PORT_MASK` and every other character kept as it was.
    """
    start, end = match.span("port")
    text = match.group(0)
    return text[: start - match.start()] + _PORT_MASK + text[end - match.start() :]


def _mask_ports(text: str) -> str:
    """Blank out the number at every structural port site in one artifact.

    Args:
        text: A rendered or frozen artifact.

    Returns:
        The same text with each port site's number replaced by
        :data:`_PORT_MASK`, so an artifact rendered at one ``port_base``
        compares equal to the same artifact rendered at another — or to the
        frozen baseline, whose ports predate the layout entirely.
    """
    for pattern in _PORT_SITES:
        text = pattern.sub(_mask_one, text)
    return text


def _ports_in(text: str) -> frozenset[int]:
    """Every port number one artifact spells at a structural site.

    The inverse of :func:`_mask_ports` over the same patterns, so the numbers
    read back here are exactly the ones the diffs below stop seeing.

    Args:
        text: A rendered or frozen artifact.

    Returns:
        The set of ports found — empty for an artifact that carries none, as
        ``landing.html`` does not: it addresses users by relative path.
    """
    return frozenset(
        int(match.group("port")) for pattern in _PORT_SITES for match in pattern.finditer(text)
    )


# --- The notice-body mask ----------------------------------------------------
# See "Notice prose is masked, not pinned" in the module docstring.

#: What a masked notice body reads as. Not prose, so a body the mask reaches can
#: never compare equal to one it missed.
_NOTICE_BODY_MASK = "<notice body>"

#: One landing-page notice's rendered body: the markdown document as HTML,
#: between the wrapper `<div>` the template emits and its close. Non-greedy, so
#: a page with several notices masks each body separately and keeps every
#: delimiter between them in the diff.
_NOTICE_BODY = re.compile(
    r'(?P<open><div class="landing-notice-body">)(?P<body>.*?)(?P<close></div>)',
    re.DOTALL,
)


def _mask_notice_bodies(text: str) -> str:
    """Blank out the prose inside every landing-page notice in one artifact.

    Args:
        text: A rendered or frozen artifact. The two that carry no notices are
            returned unchanged.

    Returns:
        The same text with each notice body replaced by
        :data:`_NOTICE_BODY_MASK`, so a render whose safety copy has been
        reworded compares equal to the frozen baseline's — while the notice's
        wrapper, id and ``<summary>`` label stay in the comparison.
    """
    return _NOTICE_BODY.sub(
        lambda match: f"{match.group('open')}{_NOTICE_BODY_MASK}{match.group('close')}", text
    )


def _notice_bodies(text: str) -> list[str]:
    """Every notice body one artifact carries, in order.

    The inverse of :func:`_mask_notice_bodies` over the same pattern, so what is
    read back here is exactly what the diffs below stop seeing.

    Args:
        text: A rendered or frozen artifact.

    Returns:
        The bodies found, as HTML — empty for the two artifacts that are not the
        landing page.
    """
    return [match.group("body") for match in _NOTICE_BODY.finditer(text)]


# --- The front-proxy image-tag mask ------------------------------------------
# See "The front proxy's image tag is masked" in the module docstring. Only the
# tag is replaced: the image NAME stays in the diff, so swapping the front proxy
# for a different image is still a difference this pin reports.

#: What a masked image tag reads as, in the same shape as :data:`_PORT_MASK`.
_IMAGE_TAG_MASK = "<tag>"

#: The front proxy's own `image:` line, and nothing else that carries a tag.
_IMAGE_TAG_SITE = re.compile(r"^(?P<lead>\s*image:\s*nginx):(?P<tag>\S+)$", re.MULTILINE)


def _mask_image_tag(text: str) -> str:
    """Blank out the front proxy's image tag in one artifact.

    Args:
        text: A rendered or frozen artifact.

    Returns:
        The same text with the tag on the nginx ``image:`` line replaced by
        :data:`_IMAGE_TAG_MASK`, so an artifact rendered against one nginx
        release compares equal to the same artifact rendered against another.
    """
    return _IMAGE_TAG_SITE.sub(rf"\g<lead>:{_IMAGE_TAG_MASK}", text)


def _image_tag_in(text: str) -> str | None:
    """The front proxy's image tag as one artifact spells it, or ``None``.

    The inverse of :func:`_mask_image_tag`, so the tag read back here is exactly
    the one the diffs below stop seeing.

    Args:
        text: A rendered or frozen artifact.

    Returns:
        The tag, or ``None`` for an artifact that carries no nginx ``image:``
        line -- ``nginx.conf`` and ``landing.html`` carry none.
    """
    match = _IMAGE_TAG_SITE.search(text)
    return match.group("tag") if match else None


#: The registry port families `EXAMPLE_CONFIG`'s roster renders, one port per
#: user in each.
_RENDERED_FAMILIES = (
    "web",
    "artifact",
    "ariel",
    "channel_finder",
    "okf",
    "system_health",
)

#: Every port the layout gives `EXAMPLE_CONFIG`, which declares no
#: `deployment.port_base` and so resolves to the default one. Derived rather
#: than typed out: the frozen baseline predates the layout, and "predates" is
#: asserted below as "spells none of these".
_LAYOUT_PORTS = frozenset(
    [default_port("nginx", base=resolve_port_base(EXAMPLE_CONFIG))]
    # The agent record's loopback publish, which every terminal dials.
    + [default_port("agent_record", base=resolve_port_base(EXAMPLE_CONFIG))]
    + [
        default_port(family, index, base=resolve_port_base(EXAMPLE_CONFIG))
        for family in _RENDERED_FAMILIES
        for index in range(len(EXAMPLE_CONFIG["modules"]["web_terminals"]["users"]))
    ]
)


# --- The allowlist -----------------------------------------------------------
# Exact rendered lines, indentation included, with the multiplicity they are
# expected at (EXAMPLE_CONFIG's roster is alice + bob, so most appear once per
# user). Literals rather than patterns on purpose: a regex here would quietly
# absorb a changed path, a renamed variable or a third user's worth of lines.

#: The identity emitter, one per identity.
_ALLOWED_COMPOSE_LINES = Counter(
    {
        "      - OSPREY_AUDIT_IDENTITY=alice": 1,
        "      - OSPREY_AUDIT_IDENTITY=bob": 1,
        # The cookie-lifecycle feature — the deliberate THIRD exception to SC6,
        # stated in its PROPOSAL. The terminal's own session-cookie lifetime now
        # travels to every per-user container, under `token` as under every
        # other method, because every method mints that cookie and the render's
        # `config.yml` is baked into the image at build time — so a deploy-time
        # edit of `auth.session_lifetime` is visible to a running container only
        # as environment. Count 2 = alice + bob. The value is the default an
        # absent `auth:` block already resolves to, so the line restates today's
        # behaviour rather than changing it.
        "      - OSPREY_TERMINAL_SESSION_LIFETIME=43200": 2,
        # The control-context tree — the FIFTH exception to SC6, on the same
        # argument as the identity emitter at the top of this list. Each per-user
        # container is told where to file the narrowing record for the operator
        # on the other end, and gets that one directory bound read-write; the
        # services that judge those writes mount the tree read-only. It is
        # unconditional because narrowing is: an operator can point their
        # terminal at another machine whether or not the deployment asked for
        # logins, and a record written only under `password` would be absent
        # exactly where nothing else is watching either. The identity in the
        # path is the roster name, the same one OSPREY_AUDIT_IDENTITY above
        # already spells, so no account, role or claim reaches this render.
        "      - OSPREY_CONTROL_CONTEXT_DIR=/app/dls_controls-assistant/var/agent_data/control_target/alice": 1,
        "      - OSPREY_CONTROL_CONTEXT_DIR=/app/dls_controls-assistant/var/agent_data/control_target/bob": 1,
        "      - ./var/agent_data/control_target/alice:/app/dls_controls-assistant/var/agent_data/control_target/alice": 1,
        "      - ./var/agent_data/control_target/bob:/app/dls_controls-assistant/var/agent_data/control_target/bob": 1,
        # The simulator's model logs — the SEVENTH exception to SC6. The
        # reference roster's deployment runs the mock, so every terminal runs
        # the composite in process and appends its model logs to the one host
        # directory `osprey sim status` names. Like the identity emitter it carries
        # no account, role or claim. Count 2 = alice + bob.
        "      - OSPREY_SIMULATOR_LOG_DIR=/app/dls_controls-assistant/var/simulator": 2,
        "      - ./var/simulator:/app/dls_controls-assistant/var/simulator": 2,
        # The guarded-run directory — the EIGHTH exception to SC6. Every
        # terminal runs the agent, and a guarded run started in any of them
        # takes the one per-target lock the deployment shares, so
        # the bind is unconditional. It carries no account, role or claim.
        # Count 2 = alice + bob.
        "      - OSPREY_GUARDED_RUN_DIR=/app/dls_controls-assistant/var/guarded_run": 2,
        "      - ./var/guarded_run:/app/dls_controls-assistant/var/guarded_run": 2,
        # The saved-value-set directory, an exception to SC6 of the same kind:
        # every terminal serves its viewer the sets a screen saved, from the
        # one directory the deployment shares, so the bind is unconditional.
        # It carries no account, role or claim. Count 2 = alice + bob.
        (
            "      - OSPREY_CANOPY_VALUE_SETS_DIR=/app/dls_controls-assistant/var/canopy_value_sets"
        ): 2,
        ("      - ./var/canopy_value_sets:/app/dls_controls-assistant/var/canopy_value_sets"): 2,
        # No new privileges — the ELEVENTH exception to SC6. nginx and every
        # terminal run with it whatever the method, and it carries no account,
        # role or claim. Count 3 = nginx + alice + bob.
        '    security_opt: ["no-new-privileges:true"]': 3,
        # The transcripts volume — the TWELFTH exception to SC6. Each terminal's
        # Claude Code transcripts sit on a volume of their own, nested over the
        # claude-config volume, whatever the method: it moves where existing
        # state is stored and carries no account, role or claim.
        "      - alice-claude-projects:/data/claude-config/projects": 1,
        "      - bob-claude-projects:/data/claude-config/projects": 1,
        "  alice-claude-projects:": 1,
        "  bob-claude-projects:": 1,
        # The spool and state directories — the THIRTEENTH exception to SC6, on
        # the same argument as the identity emitter at the top of this list. Each
        # per-user container appends its agent-record entries to its own spool
        # directory and keeps its restart state in its own state directory,
        # whatever the method: the identity in both paths is the roster name
        # OSPREY_AUDIT_IDENTITY already spells, so no account, role or claim
        # reaches this render.
        "      - OSPREY_SPOOL_DIR=/app/dls_controls-assistant/var/spool/alice": 1,
        "      - OSPREY_SPOOL_DIR=/app/dls_controls-assistant/var/spool/bob": 1,
        "      - OSPREY_STATE_DIR=/app/dls_controls-assistant/var/state/alice": 1,
        "      - OSPREY_STATE_DIR=/app/dls_controls-assistant/var/state/bob": 1,
        "      - ./var/spool/alice:/app/dls_controls-assistant/var/spool/alice": 1,
        "      - ./var/spool/bob:/app/dls_controls-assistant/var/spool/bob": 1,
        "      - ./var/state/alice:/app/dls_controls-assistant/var/state/alice": 1,
        "      - ./var/state/bob:/app/dls_controls-assistant/var/state/bob": 1,
        # The agent-record login and URL — the FOURTEENTH exception to SC6, on
        # the same argument as the spool pair above. Each per-user container is
        # handed its own record login file, named for the roster name
        # OSPREY_AUDIT_IDENTITY already spells, and the record's loopback
        # address, whatever the method. The login file joins `.env.users` in
        # an `env_file` list, which replaces the scalar form below.
        "    env_file:": 2,
        "      - .env.users": 2,
        "      - .env.agent-record.login.alice": 1,
        "      - .env.agent-record.login.bob": 1,
        "      - OSPREY_AGENT_RECORD_URL=http://127.0.0.1:<port>": 2,
        # An init process as pid 1 — the FIFTEENTH exception to SC6. Every
        # terminal image carries a headless browser whose children have to be
        # reaped, whatever the method; it carries no account, role or claim.
        # Count 2 = alice + bob (nginx runs no browser).
        "    init: true": 2,
        # A program's write authorization — the SIXTEENTH exception to SC6.
        # Every terminal reads the holders' requests and their whole write
        # ledger read-only, whatever the method: grants, ledgers and requests,
        # no account, role or claim. Count 2 = alice + bob.
        "      - OSPREY_WRITE_REQUESTS_DIR=/opt/osprey/write_authorization/requests": 2,
        "      - OSPREY_WRITE_LEDGER_VIEW_DIR=/opt/osprey/write_authorization/ledger_view": 2,
        "      - ./var/write_ledger/requests:/opt/osprey/write_authorization/requests:ro": 2,
        "      - ./var/write_ledger:/opt/osprey/write_authorization/ledger_view:ro": 2,
        # The settings-change request store — the SEVENTEENTH exception to
        # SC6. Every terminal is named the store's root and the deployment's
        # settings admins (none in this roster), and binds its own login's
        # requests read-write and the decisions on them read-only, whatever
        # the method: one login's own directories, no account, role or claim.
        # Count 2 = alice + bob.
        "      - OSPREY_SETTINGS_CHANGES_DIR=/opt/osprey/settings_changes": 2,
        "      - OSPREY_SETTINGS_ADMINS=": 2,
        "      - ./var/settings_changes/changes/alice:/opt/osprey/settings_changes/changes/alice": 1,
        "      - ./var/settings_changes/decisions/alice:"
        "/opt/osprey/settings_changes/decisions/alice:ro": 1,
        "      - ./var/settings_changes/changes/bob:/opt/osprey/settings_changes/changes/bob": 1,
        "      - ./var/settings_changes/decisions/bob:"
        "/opt/osprey/settings_changes/decisions/bob:ro": 1,
        # The person each terminal runs for, which the session is told at
        # start. From the roster name (no display_name here), rendered the same
        # under every method; no account, role or claim. Count 1 each.
        '      - "OSPREY_TERMINAL_PERSON=alice"': 1,
        '      - "OSPREY_TERMINAL_PERSON=bob"': 1,
    }
)

#: The interim per-user audit bind the pre-feature render carried — mounted at
#: the container's audit ROOT, for the executor's old refusal ledger — which no
#: longer renders: the spool and state binds above carry the trail. These, and ONLY these, may vanish
#: from the `token` render; anything else that disappears is still a failure.
_REPLACED_COMPOSE_LINES = frozenset(
    {
        "      # This user's refusal audit log (`var/audit/<user>/` on the host), bound",
        "      # so the record survives a recreate and is readable from the host.",
        "      - ./var/audit/alice:/app/dls_controls-assistant/var/audit",
        "      - ./var/audit/bob:/app/dls_controls-assistant/var/audit",
        # The scalar `env_file`, which the list carrying the agent-record
        # login above replaces.
        "    env_file: .env.users",
    }
)

#: The retired telemetry store's two carrier lines. The store is gone, and a
#: terminal now reaches the telemetry gateway through its own login file and,
#: only where the gateway is deployed, the gateway address — so these two lines
#: are deleted from the `token` render, not replaced. Nothing else may go.
_RETIRED_COMPOSE_LINES = frozenset(
    {
        "      - OSPREY_OTEL_OPENOBSERVE_HOST=127.0.0.1",
        "      - ZO_INGEST_SA_TOKEN=${ZO_INGEST_SA_TOKEN:-}",
    }
)

#: The retired LATTICE panel's per-user port line, port-masked as the edit
#: script sees it. The panel and its port family are gone, so the line is
#: deleted from the `token` render, not replaced.
_RETIRED_PANEL_COMPOSE_LINES = frozenset({"      - OSPREY_LATTICE_DASHBOARD_PORT=<port>"})

#: The per-user healthcheck comment as the pre-feature render worded it, when
#: `osprey web`'s bare default was the fixed constant 8087. The port-block
#: layout rewords it (the default is now the `web` slot at the deployment's
#: base), so these exact comment lines — and ONLY these — may be replaced in
#: the `token` render. The frozen copy keeps the old wording: it is a
#: historical record and is never refreshed (see the module docstring).
_REWORDED_COMPOSE_LINES = frozenset(
    {
        "      # osprey web's own default listen port is the fixed constant 8087",
        "      # (cli/web_cmd.py) — only relevant to a bare `osprey web` with no",
        "      # OSPREY_WEB_PORT override. Every per-user container here sets",
        "      # OSPREY_WEB_PORT above, so the probe targets the ACTUAL bound port,",
        "      # never the bare 8087 default. Probed via bind_host itself (not a",
        '      # hardcoded "127.0.0.1" literal) since that\'s the same loopback',
        "      # address OSPREY_TERMINAL_BIND_HOST bakes into the app's own bind.",
    }
)

#: Two comment lines in the `token` render's ungated location, as the frozen
#: baseline worded them when a roster entry could still declare `login: false`
#: and land on the same branch. That key is retired, so the comment no longer
#: names it; these exact lines — and ONLY these — may be replaced in the
#: `token` render. The directives around them are untouched.
_REWORDED_NGINX_LINES = frozenset(
    {
        "        # off, or this entry declared `login: false` — so the two headers that",
        "        # carry one are handled the other way round from the gated branch above.",
    }
)

#: The content server's catch-all name, which the one-origin rule (SC6
#: exception 6) replaces with the origin's host. This line — and ONLY this one —
#: may be replaced in the `token` render.
_REPLACED_NGINX_LINES = frozenset({"    server_name _;"})

#: The two lines the kept upstream connections (SC6 exception 18) replace, as
#: the port mask leaves them: each terminal's `proxy_pass`, which now names its
#: `upstream` block, and the `Connection: close` of a request that is no
#: websocket handshake. These lines — and ONLY these — may be replaced for it.
_REROUTED_NGINX_LINES = frozenset(
    {
        "        proxy_pass http://127.0.0.1:<port>/;",
        "    '' close;",
    }
)

#: The terminal-starting page's one response line. Read out of the tracked
#: golden rather than spelled here: the page carries the deployment's palette
#: and a script, `test_golden_render.py` already holds those bytes to the
#: renderer's, and what this module pins is that the page is ONE added line.
_STARTING_PAGE_RETURN = next(
    line
    for line in (Path(__file__).parent / "golden" / "nginx.conf").read_text().splitlines()
    if line.startswith("        return 503 '<!doctype html>")
)

#: Task 4.7 (nginx-identity-headers), ungated arm. Four clears per `/u/<user>/`
#: location, and NOTHING else: no `auth_request_set`, no forward, no `/auth/`
#: location — those render only with authentication on.
_ALLOWED_NGINX_LINES = Counter(
    {
        '        proxy_set_header X-Osprey-Auth-Account "";': 2,
        '        proxy_set_header X-Osprey-Auth-Subject "";': 2,
        '        proxy_set_header X-Osprey-Auth-Role "";': 2,
        '        proxy_set_header X-Osprey-Auth-Role-Source "";': 2,
        # The one-origin rule — the SIXTH exception to SC6. The content server
        # names the origin's host, and a default server on the same listener
        # sends every other name there. It is a perimeter rule that renders the
        # same under every method, carries no account, role or claim, and names
        # only the host `deploy.fqdn` already sets. The redirect server's own
        # `server_name _;` pairs with the baseline line the content server's
        # name replaces, so difflib counts one of each here.
        "    server_name dls-deploy.dls.example.org;": 1,
        "server {": 1,
        "    listen <port> default_server;": 1,
        "    listen [::]:<port> default_server;": 1,
        "    server_name _;": 1,
        "    access_log /dev/stdout osprey_sanitized;": 1,
        "    return 301 http://dls-deploy.dls.example.org:<port>$request_uri;": 1,
        # Its closing brace is counted with the `upstream` blocks' two below.
        # The terminal-starting page — the TENTH exception to SC6. Each of
        # the two proxying locations sends nginx's own 502 to one named
        # location, which answers with a 503 waiting page. difflib pairs the
        # named location's closing brace with the baseline's, so it counts as
        # an indented `}` here.
        "        error_page 502 = @osprey_terminal_starting;": 2,
        "    location @osprey_terminal_starting {": 1,
        "        default_type text/html;": 1,
        "        add_header Retry-After 5 always;": 1,
        '        add_header Cache-Control "no-store" always;': 1,
        _STARTING_PAGE_RETURN: 1,
        "    }": 1,
        # The kept upstream connections — the EIGHTEENTH exception to SC6. One
        # `upstream` block per terminal (alice + bob), the `proxy_pass` that
        # names it, and the empty `Connection` of a plain request.
        "upstream osprey_terminal_alice {": 1,
        "upstream osprey_terminal_bob {": 1,
        "    server 127.0.0.1:<port>;": 2,
        "    keepalive 16;": 2,
        "    keepalive_timeout 4s;": 2,
        "}": 3,
        "        proxy_pass http://osprey_terminal_alice/;": 1,
        "        proxy_pass http://osprey_terminal_bob/;": 1,
        "    '' '';": 1,
    }
)

#: The token-login badge — SC6 exception 4, and the only one an operator sees.
#: The audit trail and the identity headers are still invisible to this page;
#: what is added is the badge's three style rules and the two spans each user
#: card renders (EXAMPLE_CONFIG's roster is alice + bob, and under `token` every
#: card is a token-login card, which is the whole reason the badge exists).
#:
#: The declaration lines are pinned as difflib aligns them, which is why a few
#: read oddly: `max-width: 100%;` and `color: var(--text-secondary);` appear
#: twice and `}` three times, while `overflow`/`text-overflow`/`white-space`
#: appear once each — the rest matched identical declarations already in the
#: stylesheet and are not insertions at all. That is a property of the edit
#: script, not of the rules; the rules themselves are readable in
#: `landing.html.j2` and in `golden/landing.html`.
_ALLOWED_LANDING_LINES: Counter[str] = Counter(
    {
        "    .landing-card-token {": 1,
        "      align-self: flex-start;": 1,
        "      max-width: 100%;": 2,
        "      margin: 0.05rem 0 0.1rem;": 1,
        "      padding: 0.12rem 0.55rem;": 1,
        "      border: 1px solid var(--border-default);": 1,
        "      border-radius: 999px;": 1,
        "      font-size: 0.68rem;": 1,
        "      font-weight: 600;": 1,
        "      letter-spacing: 0.05em;": 1,
        "      text-transform: uppercase;": 1,
        "      color: var(--text-secondary);": 2,
        "      overflow: hidden;": 1,
        "      text-overflow: ellipsis;": 1,
        "      white-space: nowrap;": 1,
        "    }": 3,
        "    .landing-card-token-hint {": 1,
        "      font-size: 0.72rem;": 1,
        "      line-height: 1.35;": 1,
        "    .landing-card-token-hint code {": 1,
        '      font-family: ui-monospace, "JetBrains Mono", monospace;': 1,
        "      word-break: break-all;": 1,
        '            <span class="landing-card-token">login link</span>': 2,
        (
            '            <span class="landing-card-token-hint">entered via a login link'
            " — <code>osprey users login-url alice</code></span>"
        ): 1,
        (
            '            <span class="landing-card-token-hint">entered via a login link'
            " — <code>osprey users login-url bob</code></span>"
        ): 1,
        # The render badge — exception 9: one per user card, naming the
        # default tier EXAMPLE_CONFIG's roster runs.
        '            <span class="landing-card-sublabel">assistant</span>': 2,
        # The tab icon — exception 12: the page's one icon link.
        f'  <link rel="icon" type="image/svg+xml" href="{favicon_data_uri()}">': 1,
        # The page-ready mark — exception 17: the <html> line it rewords.
        '<html lang="en" data-page-ready="true">': 1,
    }
)

#: The landing lines exception 17 rewords: the <html> line, which now carries the
#: page-ready mark.
_REWORDED_LANDING_LINES = frozenset({'<html lang="en">'})

_ALLOWED = {
    "docker-compose.web.yml": _ALLOWED_COMPOSE_LINES,
    "nginx.conf": _ALLOWED_NGINX_LINES,
    "landing.html": _ALLOWED_LANDING_LINES,
}


def _baseline(name: str) -> str:
    """The frozen pre-feature artifact, with its one per-checkout sentinel resolved."""
    return (_BASELINE_DIR / name).read_text().replace(_REPO_ID_SENTINEL, _rendered_repo_id())


def _token_render() -> dict[str, str]:
    """Today's render of the SC6 shape: no ``auth:``, no ``authorization:``.

    The absent stanza is the ``token`` posture, because that is the default
    `_auth_tls_context` supplies. The explicit spelling is
    :func:`_explicit_token_render`, and the two are pinned equal below.
    """
    return render_web_terminals(EXAMPLE_CONFIG, facility_name=FACILITY_NAME)


def _explicit_token_render() -> dict[str, str]:
    """The same posture written out: ``auth: {method: token}``, roles off."""
    explicit = copy.deepcopy(EXAMPLE_CONFIG)
    explicit["modules"]["web_terminals"]["auth"] = {"method": "token"}
    return render_web_terminals(explicit, facility_name=FACILITY_NAME)


def _is_comment(line: str) -> bool:
    """True for a comment or blank line in the two ``#`` dialects (compose, nginx)."""
    stripped = line.strip()
    return not stripped or stripped.startswith("#")


def _comment_mask(lines: list[str]) -> list[bool]:
    """Which of *lines* are comment or blank, for the artifact they came from.

    The third artifact is a stylesheet inside a page, and CSS comments SPAN
    lines: ``/*`` opens one and ``*/`` closes it, with prose in between that
    starts with an ordinary word. A per-line predicate cannot see that, so the
    block state is carried down the artifact here instead. Without it the
    interior of a rule's explanatory comment reads as inserted directives, and
    the allowlist below would have to pin prose line by line — the one thing
    :func:`_assert_added_directives_are_exactly_allowed` exists to avoid.

    Args:
        lines: One whole artifact's lines, in order — not a slice, since the
            state is only correct when the opener was seen.

    Returns:
        One boolean per input line, true where the line is blank, a ``#``
        comment, or any part of a ``/* … */`` block including its delimiters.
    """
    mask: list[bool] = []
    in_block = False
    for line in lines:
        stripped = line.strip()
        if in_block:
            mask.append(True)
            in_block = "*/" not in stripped
            continue
        if stripped.startswith("/*"):
            mask.append(True)
            in_block = "*/" not in stripped[2:]
            continue
        mask.append(_is_comment(line))
    return mask


def _opcodes(
    name: str, artifacts: dict[str, str] | None = None
) -> tuple[list[str], list[str], list[tuple]]:
    """Baseline lines, current lines, and the line-level edit script between them.

    Both sides are port-masked, notice-body-masked and image-tag-masked first
    (see the module docstring), so the edit script reports structure and never
    renumbering, a reworded safety notice or a base-image release.

    ``artifacts`` defaults to the absent-stanza render; pass the explicit-token
    render to hold that spelling to the same frozen baseline.
    """
    rendered = _token_render() if artifacts is None else artifacts
    old = _masked(_baseline(name)).splitlines()
    new = _masked(rendered[_ARTIFACTS[name]]).splitlines()
    return old, new, difflib.SequenceMatcher(a=old, b=new, autojunk=False).get_opcodes()


def _masked(text: str) -> str:
    """One artifact with every mask applied, in the order the diffs see them."""
    return _mask_image_tag(_mask_notice_bodies(_mask_ports(text)))


def test_the_frozen_baseline_really_predates_the_feature() -> None:
    """Anti-tamper: the baseline must not contain the feature it is the baseline
    FOR. Refreshing ``golden/pre_audit_roles/`` from the current renderer is the
    one way to make every test below pass while proving nothing, so the markers
    this module allowlists are asserted ABSENT from the frozen copy."""
    for name in _ARTIFACTS:
        assert (_BASELINE_DIR / name).is_file(), f"missing frozen baseline: {name}"
        assert (_BASELINE_DIR / name).read_text().strip(), f"empty frozen baseline: {name}"

    compose = (_BASELINE_DIR / "docker-compose.web.yml").read_text()
    assert "OSPREY_AUDIT_IDENTITY" not in compose
    # The identity-addressed target is the feature's marker; the baseline may
    # carry the interim root-of-`var/audit` bind it replaces (see the module
    # docstring), so the bare `/var/audit/` substring is not the test.
    assert "/app/dls_controls-assistant/var/audit/alice" not in compose
    assert "/app/dls_controls-assistant/var/audit/bob" not in compose
    assert "OSPREY_CONTROL_CONTEXT_DIR" not in compose
    assert "/var/agent_data/control_target/alice" not in compose
    assert "OSPREY_SPOOL_DIR" not in compose
    assert "OSPREY_STATE_DIR" not in compose
    for line in _REPLACED_COMPOSE_LINES:
        assert line in compose, (
            f"the frozen baseline lacks the interim bind it is said to carry: {line!r}"
        )
    for line in _REWORDED_COMPOSE_LINES:
        assert line in compose, (
            f"the frozen baseline lacks the pre-layout comment it is said to carry: {line!r}"
        )
    for line in _RETIRED_COMPOSE_LINES:
        assert line in compose, (
            f"the frozen baseline lacks the retired store line it is said to carry: {line!r}"
        )
    for line in _RETIRED_PANEL_COMPOSE_LINES:
        assert line in _masked(compose), (
            f"the frozen baseline lacks the retired panel line it is said to carry: {line!r}"
        )

    nginx = (_BASELINE_DIR / "nginx.conf").read_text()
    for line in _REPLACED_NGINX_LINES:
        assert line in nginx, (
            f"the frozen baseline lacks the catch-all name it is said to carry: {line!r}"
        )
    for line in _REROUTED_NGINX_LINES:
        assert line in _masked(nginx), (
            f"the frozen baseline lacks the direct upstream line it is said to carry: {line!r}"
        )
    for line in _REWORDED_NGINX_LINES:
        assert line in nginx, (
            f"the frozen baseline lacks the pre-retirement comment it is said to carry: {line!r}"
        )
    assert "X-Osprey-Auth-Subject" not in nginx
    assert "X-Osprey-Auth-Role" not in nginx

    _assert_the_frozen_ports_predate_the_layout()
    _assert_the_notice_body_mask_still_matches()
    _assert_the_frozen_image_tag_predates_the_current_default()


def _assert_the_notice_body_mask_still_matches() -> None:
    """The notice-body mask hides prose only while it is finding prose to hide.

    A mask that stopped matching — a renamed wrapper class, a notice the page no
    longer renders — would let the bodies vanish from BOTH sides of every diff
    and report nothing, so the count is asserted equal here instead. The bodies
    themselves stay outside the comparison; how many sections the page carries
    does not.
    """
    frozen = _notice_bodies(_baseline("landing.html"))
    live = _notice_bodies(_token_render()[_ARTIFACTS["landing.html"]])

    assert frozen, (
        "the frozen landing baseline carries no notice body — the mask's wrapper "
        "spelling no longer matches the artifact it was written for"
    )
    assert len(live) == len(frozen), (
        f"the `token` landing page renders {len(live)} notice section(s) where the "
        f"pre-feature render had {len(frozen)}. The mask hides a notice's PROSE, "
        f"never whether the section is there."
    )


def _assert_the_frozen_ports_predate_the_layout() -> None:
    """The same anti-tamper argument, for the one axis the port mask hides.

    Every marker above is one the diffs still see, so a refreshed baseline is
    caught there. The ports are the exception: :func:`_mask_ports` blanks them
    on both sides, so a refreshed baseline's renumbered ports would slip
    through every comparison in this module unnoticed. They are therefore read
    back unmasked here, and the claim is the strongest one available without
    naming a single old number — the frozen copy spells ports the layout does
    not produce for this config, and today's render spells only ports it does.
    A copy regenerated from the current renderer fails both halves.
    """
    live = frozenset().union(*(_ports_in(text) for text in _token_render().values()))
    assert live, "today's render spells no port at all — the mask has stopped matching anything"
    assert live <= _LAYOUT_PORTS, (
        f"today's `token` render spells port(s) the layout does not give this config: "
        f"{sorted(live - _LAYOUT_PORTS)}. Either a port escaped the layout, or "
        f"`_RENDERED_FAMILIES` no longer names every family this config renders."
    )

    frozen = frozenset().union(
        *(_ports_in((_BASELINE_DIR / name).read_text()) for name in _ARTIFACTS)
    )
    assert frozen, "the frozen baseline spells no port at all — it is not the artifact it claims"
    assert frozen.isdisjoint(_LAYOUT_PORTS), (
        f"the frozen baseline spells port(s) only the CURRENT layout produces: "
        f"{sorted(frozen & _LAYOUT_PORTS)}. `golden/pre_audit_roles/` predates the "
        f"layout and must never be regenerated from the current renderer — see the "
        f"module docstring."
    )


def _assert_the_frozen_image_tag_predates_the_current_default() -> None:
    """The same anti-tamper argument, for the other axis a mask hides.

    :func:`_mask_image_tag` blanks the front proxy's tag on both sides, so a
    refreshed baseline's tag would slip through every comparison in this module.
    It is therefore read back unmasked here: the frozen copy must spell a tag
    the renderer's current default does not, which a copy regenerated from the
    current renderer cannot do.
    """
    live = _image_tag_in(_token_render()["docker-compose.web.yml"])
    assert live, "today's render spells no front-proxy image tag — the mask has stopped matching"
    assert live == UPSTREAM_IMAGES["nginx"].split(":", 1)[1], (
        f"today's `token` render spells front-proxy tag {live!r}, which is not the "
        f"renderer's default {UPSTREAM_IMAGES['nginx']!r} — the mask is watching a line "
        f"the renderer no longer owns."
    )

    frozen = _image_tag_in((_BASELINE_DIR / "docker-compose.web.yml").read_text())
    assert frozen, "the frozen baseline spells no front-proxy image tag"
    assert frozen != live, (
        f"the frozen baseline spells the same front-proxy tag as today's render "
        f"({frozen!r}), so it can no longer be shown to predate the current "
        f"default. Restore `golden/pre_audit_roles/` from the commit that froze it."
    )


def test_the_frozen_golden_holds_todays_token_bytes_under_both_spellings() -> None:
    """Why ``token`` is the default, stated as a test rather than as an argument.

    ``EXAMPLE_CONFIG`` omits ``auth:`` entirely, and `_auth_tls_context` defaults
    the missing block to ``"token"`` — so the first assertion is that the written
    and the defaulted spelling are one posture, not two. It is pinned rather than
    assumed because everything else in this module renders the DEFAULTED
    spelling: if the two ever forked, the whole allowlist would be guarding only
    one of them.

    The loop then holds the EXPLICIT spelling to the frozen pre-feature golden
    through the same allowlist, which proves one direction only — that this
    render ADDS nothing beyond the two SC6 exceptions.
    `test_no_pre_feature_line_is_removed_or_reworded` supplies the other
    direction (nothing is removed or reworded) for the defaulted spelling, and
    the asserted equality above is what extends that half to this one.

    Together they say the golden is unchanged. It was copied out of a commit
    where the only posture that could produce it was ``auth.method: none`` — so
    the bytes ``none`` shipped are the bytes ``token`` renders, and defaulting
    the absent stanza to ``token`` hands a facility a posture that has been
    running all along.

    When this fails, read WHICH half failed. A failed equality means the
    explicit and defaulted paths through `_auth_tls_context` have forked. A
    failed loop means the ``token`` render grew a line — most likely because
    ``none``'s open-mode secret injection reached a branch that is not gated on
    ``inject_secret``, which is a bug in the template, not in this pin.
    """
    explicit = _explicit_token_render()
    assert explicit == _token_render()

    for name in _ARTIFACTS:
        _assert_added_directives_are_exactly_allowed(name, explicit)


def test_no_pre_feature_line_is_removed_or_reworded() -> None:
    """Half of "byte-identical EXCEPT": the feature may only ADD. Every baseline
    line — directives, comments and blanks alike — must still be there, in
    order. A reworded comment, a re-indented directive or a dropped blank line
    fails here even though the allowlist below would never see it (it inspects
    insertions only)."""
    for name in _ARTIFACTS:
        old, new, opcodes = _opcodes(name)
        replaceable = (
            _REPLACED_COMPOSE_LINES
            | _REWORDED_COMPOSE_LINES
            | _RETIRED_COMPOSE_LINES
            | _RETIRED_PANEL_COMPOSE_LINES
            if name == "docker-compose.web.yml"
            else _REPLACED_NGINX_LINES | _REWORDED_NGINX_LINES | _REROUTED_NGINX_LINES
            if name == "nginx.conf"
            else _REWORDED_LANDING_LINES
        )
        lost = [
            (tag, old[i1:i2], new[j1:j2])
            for tag, i1, i2, j1, j2 in opcodes
            if tag in ("delete", "replace") and not set(old[i1:i2]) <= replaceable
        ]
        assert not lost, (
            f"{name}: the `token` render no longer contains lines the pre-feature "
            f"render had. SC6 permits additions only: {lost}"
        )


def test_landing_page_adds_exactly_the_token_login_badge() -> None:
    """The landing page's whole SC6 exception: the badge, and nothing else.

    This assertion used to be byte identity — the strictest form of SC6, back
    when this artifact had no exception at all. It has one now (exception 4 in
    the module docstring), and the change was deliberate: the page's silence
    about `token` was not fidelity to the pre-feature render, it was the page
    telling an operator that every terminal is one click away when not one of
    them is reachable without a URL `osprey users login-url` mints. The bytes it
    was pinned to were dishonest bytes.

    What the pin becomes is the same guarantee one step weaker and stated
    exactly: today's `token` landing page is the frozen one PLUS the badge's
    style rules and the two spans per user card, and the render badge
    (exception 9), and nothing at all besides.
    Anything else that appears on this page — a role, a login form, a claim —
    still fails here, which is what SC6 was ever protecting.
    """
    _assert_added_directives_are_exactly_allowed("landing.html")


def test_compose_adds_exactly_the_audit_emitters_and_mounts() -> None:
    """The compose overlay's whole SC6 exception list, above. Set-with-multiplicity equality both ways, so a
    stray new line fails AND a silently dropped spool or state mount fails."""
    _assert_added_directives_are_exactly_allowed("docker-compose.web.yml")


def test_nginx_adds_exactly_the_identity_header_clears_and_the_one_origin_rule() -> None:
    """The nginx config's whole SC6 exceptions: the four clears, once each in
    each of the two ungated `/u/<user>/` locations, from task 4.7, and the
    one-origin rule's server name and redirect server. Nothing from the gated
    arm may appear here — no `auth_request_set`, no forward — and the count
    catches a clear that reached only one of the two locations."""
    _assert_added_directives_are_exactly_allowed("nginx.conf")


def test_no_authorization_vocabulary_reaches_a_roles_off_render() -> None:
    """The intent behind the allowlist, stated directly. A deployment that
    declared no ``authorization:`` block must carry no role machinery in any
    artifact: not a role claim, not a role map, not a sidecar recheck. This
    catches a whole class of leak in one assertion, including in the comment
    text the line allowlist deliberately ignores."""
    artifacts = _token_render()
    for key, text in artifacts.items():
        for marker in (
            "OSPREY_AUTH_ROLE_CLAIM",
            "OSPREY_AUTH_ROLE_MAP",
            # Imported rather than typed: a rename that reached only the sidecar
            # would leave this guard watching a spelling nothing emits any more.
            ENV_ROSTER_ROLE_PREFIX,
            "auth_request_set",
            "$osprey_auth_subject",
            "$osprey_auth_role",
        ):
            assert marker not in text, (
                f"{key}: {marker!r} reached a render with no authentication and no "
                f"authorization block"
            )


@pytest.mark.parametrize(
    "access",
    ["any", ["roster"], ["domain:example.com"], ["self", "user:carol@example.com"]],
)
def test_no_admission_rule_reaches_a_wall_less_render(access) -> None:
    """A card's `access` says who may OPEN it, which only has meaning behind a
    login wall. With none standing there is no session to open a card with, so
    no spelling of the rule — the `any` token or a principal list — may leave a
    marker in any artifact.

    Pinned for the list forms too, because they are the ones that carry data
    about people: a `user:`/`domain:` list naming identities must not be
    written into a render that has no sidecar to read it.
    """
    config = copy.deepcopy(EXAMPLE_CONFIG)
    config["modules"]["web_terminals"]["users"] = [
        {"name": "ops", "index": 0, "access": access},
        {"name": "alice", "index": 1},
    ]

    for key, text in render_web_terminals(config).items():
        assert ENV_ROSTER_ACCESS_PREFIX not in text, (
            f"{key}: an admission rule reached a render with no authentication"
        )
        assert "carol@example.com" not in text, (
            f"{key}: a named identity reached a wall-less render"
        )


def test_the_token_render_has_no_auth_sidecar_service_at_all() -> None:
    """The structural reason the allowlist above stays short, pinned so it cannot
    quietly stop being true.

    Everything the sidecar carries — its password hashes, its mapped subjects,
    its OIDC settings, its role claim/map, its per-user
    ``OSPREY_AUTH_ROSTER_ROLE_<suffix>`` bindings — lives inside a service that
    ``auth.method: token`` never renders (only ``password``/``oidc`` stand one
    up). So work on the sidecar's environment block cannot move this render, and
    lines from it must never be added to the SC6 allowlist: the allowlist asserts
    equality in BOTH directions, so an entry that never renders here would fail
    as a missing exception rather than pass as a permitted one.

    If this test ever fails, a deployment that asked for no login wall has grown
    a login service anyway, and that is the finding — not the allowlist's
    shortness."""
    compose = yaml.safe_load(_token_render()["docker-compose.web.yml"])

    assert set(compose["services"]) == {"nginx", "web-alice", "web-bob"}


def _assert_added_directives_are_exactly_allowed(
    name: str, artifacts: dict[str, str] | None = None
) -> None:
    """Every inserted non-comment line is in the allowlist for ``name``, at the
    expected multiplicity, and every allowlisted line was actually inserted.

    ``artifacts`` defaults to the absent-stanza render; the explicit-token
    spelling is held to the same allowlist by
    `test_the_frozen_golden_holds_todays_token_bytes_under_both_spellings`.

    Comments are excluded on purpose: pinning prose line by line would duplicate
    the golden fixture without adding a guarantee, and reworded prose is already
    caught by `test_no_pre_feature_line_is_removed_or_reworded` (which sees
    comments) plus `test_no_authorization_vocabulary_reaches_a_roles_off_render`
    (which reads the comment text for the vocabulary that must not appear).
    """
    _old, new, opcodes = _opcodes(name, artifacts)
    is_comment = _comment_mask(new)
    inserted = Counter(
        new[j]
        for tag, _i1, _i2, j1, j2 in opcodes
        if tag in ("insert", "replace")
        for j in range(j1, j2)
        if not is_comment[j]
    )

    unexpected = inserted - _ALLOWED[name]
    missing = _ALLOWED[name] - inserted
    assert not unexpected, (
        f"{name}: line(s) added to the `token` render that SC6 does not allow. "
        f"Add them to the allowlist only if they genuinely belong in a render "
        f"that asked for neither logins nor roles: {sorted(unexpected.elements())}"
    )
    assert not missing, (
        f"{name}: SC6's allowed exception(s) are no longer being rendered — the "
        f"audit trail or the identity-header clears went missing: "
        f"{sorted(missing.elements())}"
    )
