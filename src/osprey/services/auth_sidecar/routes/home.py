"""The landing page behind sign-in: ``landing.visibility: signed_in``.

A public landing page lists every roster card, which tells anyone who loads
the deployment's root who works there, which tiers exist and which shared
services run. Under ``signed_in`` nginx sends ``/`` here instead of serving that
page as a file, and this route answers in one of three ways:

* **No usable session** — no cookie, or one that does not verify — is a 302 to
  the card-less sign-in, which returns here afterwards. Nothing about the
  roster is in the response.
* **A session that opens no card** — what a browser holds after logging out of
  its last card, or a history reader with no terminal — gets a page with the
  facility's name and one sign-in button. It does not redirect: under an
  identity provider that keeps its own session, an automatic redirect would
  sign the person straight back in, and logout would do nothing visible.
* **A session that opens at least one card** gets the landing page the build
  rendered, every card on it, and each card this session does not open marked
  locked.

**Locked means what ``/verify`` would answer.** A card is open when the
session holds an unexpired entry for it and that entry passes
:func:`~osprey.services.auth_sidecar.routes.verify.check_entry`, the same
per-entry check every terminal request goes through. The page cannot show a
card as open that the perimeter would refuse, nor the reverse. The mark is a
hint, not a gate: a locked card keeps its link, so a card this browser logged
out of can be opened again, and following the link to a card the person is not
admitted to ends where it always did, at the perimeter's refusal.

**One template.** The page is ``landing.html.j2``, the template the build
renders the public page from, rendered from the context the build wrote beside
it. No second page exists to fall out of step with the first.
"""

from __future__ import annotations

import json
import logging
from functools import lru_cache
from importlib.resources import as_file, files
from typing import Annotated, Any
from urllib.parse import quote

from fastapi import APIRouter, Cookie, Depends, HTTPException, Response
from fastapi.responses import HTMLResponse, RedirectResponse
from jinja2 import Environment, FileSystemLoader

from ..app import AuthSettings, get_revocation_store, get_session_codec, get_settings
from ..exceptions import InvalidSessionError
from ..revocation import RevocationStore
from ..sessions import SESSION_COOKIE_NAME, SessionCodec, SessionState
from .entry import ENTRY_PATH
from .login import _NO_STORE_HEADERS
from .verify import check_entry

logger = logging.getLogger(__name__)

router = APIRouter()

HOME_PATH = "/auth/home"
"""Where nginx's ``location = /`` sends every request under ``signed_in``."""

LANDING_PATH = "/"
"""The landing page's public address, and where a sign-in from it returns."""

_TEMPLATE_PACKAGE_PATH = "templates/modules/web_terminals"
"""Where ``landing.html.j2`` ships, the same path the build renders it from."""

_LANDING_TEMPLATE = "landing.html.j2"

SIGN_IN_LABEL = "Sign in"
"""The one button the signed-out page shows."""


def sign_in_url() -> str:
    """The card-less sign-in, asked to return to the landing page."""
    return f"{ENTRY_PATH}?next={quote(LANDING_PATH, safe='')}"


@lru_cache(maxsize=4)
def load_context(path: str) -> dict[str, Any]:
    """Read the build's landing context once per path.

    The file is mounted read-only and changes only with a re-render, which
    recreates this container, so one read per process is enough.

    Args:
        path: The context file the build wrote.

    Returns:
        The decoded context.

    Raises:
        ValueError: When the file does not hold a JSON object.
    """
    with open(path, encoding="utf-8") as handle:
        context = json.load(handle)
    if not isinstance(context, dict):
        raise ValueError(f"landing context {path!r} is not a JSON object")
    return context


@lru_cache(maxsize=1)
def _environment() -> Environment:
    """The template environment the build renders the landing page with.

    Autoescape on, and the same two search roots
    :func:`~osprey.deployment.web_terminals.render.render_web_terminals` uses.
    """
    template_dir = files("osprey").joinpath(_TEMPLATE_PACKAGE_PATH)
    with as_file(template_dir) as template_path:
        search_path = [str(template_path), str(template_path.parents[1])]
    return Environment(loader=FileSystemLoader(search_path), autoescape=True)


def open_cards(
    state: SessionState, settings: AuthSettings, revocations: RevocationStore, now: float
) -> frozenset[str]:
    """Every roster card this session opens, by ``/verify``'s own per-entry check.

    Args:
        state: The decoded session.
        settings: The deployment's frozen settings.
        revocations: The revocation store logout writes.
        now: The codec's clock.

    Returns:
        The roster cards the session opens; empty when it was revoked.
    """
    if revocations.is_revoked(state.session_id):
        return frozenset()
    opened: set[str] = set()
    for card in settings.users:
        if not state.is_unlocked(card, now):
            continue
        entry = state.entry(card)
        if entry is not None and check_entry(card, entry, settings) is None:
            opened.add(card)
    return frozenset(opened)


def mark_locked(groups: list[dict[str, Any]], opened: frozenset[str]) -> list[dict[str, Any]]:
    """The build's groups with every card this session does not open marked locked.

    An item names its roster card under ``card``; link items carry no such key
    and are never locked.

    Args:
        groups: The context's ``groups``.
        opened: The cards the session opens.

    Returns:
        New group dicts; the cached context is left untouched.
    """
    marked: list[dict[str, Any]] = []
    for group in groups:
        items = []
        for item in group.get("items", []):
            card = item.get("card")
            if isinstance(card, str) and card and card not in opened:
                item = {**item, "locked": True}
            items.append(item)
        marked.append({**group, "items": items})
    return marked


def _page(context: dict[str, Any], **overrides: Any) -> HTMLResponse:
    """Render the landing template from ``context`` with ``overrides`` applied."""
    html = _environment().get_template(_LANDING_TEMPLATE).render(**{**context, **overrides})
    return HTMLResponse(html, status_code=200, headers=_NO_STORE_HEADERS)


@router.get(HOME_PATH)
async def home(
    settings: Annotated[AuthSettings, Depends(get_settings)],
    codec: Annotated[SessionCodec, Depends(get_session_codec)],
    revocations: Annotated[RevocationStore, Depends(get_revocation_store)],
    session_cookie: Annotated[str | None, Cookie(alias=SESSION_COOKIE_NAME)] = None,
) -> Response:
    """Serve the landing page to a signed-in browser, or send it to sign in.

    Args:
        settings: The deployment's frozen settings.
        codec: The app's session codec and clock.
        revocations: The revocation store logout writes.
        session_cookie: The browser's session cookie, if it sent one.

    Returns:
        A 302 to the card-less sign-in without a usable session; otherwise the
        landing page, or the signed-out page when the session opens no card.

    Raises:
        HTTPException: 404 when this deployment's landing page is public.
    """
    if not settings.landing_context_path:
        raise HTTPException(status_code=404, headers=_NO_STORE_HEADERS)
    if not session_cookie:
        return RedirectResponse(sign_in_url(), status_code=302, headers=_NO_STORE_HEADERS)
    try:
        state = codec.decode(session_cookie)
    except InvalidSessionError:
        logger.debug("landing: session cookie rejected; sending the browser to sign in")
        return RedirectResponse(sign_in_url(), status_code=302, headers=_NO_STORE_HEADERS)

    context = load_context(settings.landing_context_path)
    opened = open_cards(state, settings, revocations, codec.now())
    if not opened:
        # Signed out of every card. One button, and nothing that names anyone.
        return _page(
            context,
            groups=[
                {
                    "label": "",
                    "items": [{"label": SIGN_IN_LABEL, "url": sign_in_url(), "sign_in": True}],
                }
            ],
            notices=[],
            footer="",
        )
    return _page(context, groups=mark_locked(list(context.get("groups", [])), opened))
