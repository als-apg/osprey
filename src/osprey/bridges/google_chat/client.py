"""Google Chat REST calls the bridge makes, over one discovery service object.

:class:`ChatClient` is a thin mapper onto the Chat v1 ``spaces.messages`` surface,
plus the one ``spaces.members.list`` read the room roster makes, and nothing more: it assembles the message body (text, threading, ``cardsV2``),
issues the call, and hands the parsed resource back. It carries **no retry and
no swallow policy** for posting — a failed create raises on its first failure —
with the one exception of Chat's rate limit (see `Rate limits`_ below).

That is deliberate rather than unfinished. The engine's crash-safety ordering is
built on the outbound members' *failure* contracts (see
:mod:`osprey.bridges.core.ports`): ``post_answer`` and ``post_giveup`` MUST raise
so a lost message is re-delivered next cycle, while ``post_ack`` and
``deliver_files`` must swallow so a cosmetic failure never un-delivers an answer.
Those are four different policies over the *same* REST call, so the call site —
``GoogleChatOps`` — is the only place that can choose correctly. A retry or an
``except`` hidden down here would fight all four.

:meth:`ChatClient.list_members` raises like ``create_message``: listing a space's
members runs under the same ``chat.bot`` app authentication as every post, so it
needs no new scope, and whether a failed listing matters is the roster's call.

:meth:`ChatClient.get_message` is the one exception, and only because its single
caller is reply-context enrichment: a Chat hiccup there degrades to answering
without the quoted context, so it returns ``None`` instead of raising.

Permanent refusals
------------------
One thing IS classified here rather than passed through: a failure that says the
destination itself is closed to the app for good — ``403 "This Chat app is not a
member of this space."`` after the app was removed from a space, or a ``404`` for
a space that no longer exists — is re-raised as
:class:`~osprey.bridges.core.errors.UndeliverableError` (with the original as its
cause). That is not a policy but a fact about the failure: every retry of that
post will be refused the same way, and the engine needs to know it to stop
retrying instead of failing the same message once per drain pass. Any other
``403`` — a missing scope, a disabled API — is a bridge-wide misconfiguration that
one fix clears for every destination, so it stays the ordinary raise it always was.

Rate limits
-----------
The other failure classified here is Chat's write quota: about one message create
per second per space. An answer travels as several chunks posted back to back,
and a 429 part-way through used to raise, so the engine re-delivered the WHOLE
answer from its first chunk next cycle — re-posting what had landed and tripping
the same quota again. Two things keep a post under it, both here because the
quota is shared by every thread posting into a space and this one client, behind
its one lock, is what every post goes through:

* consecutive creates are spaced at least :data:`WRITE_INTERVAL` apart;
* a ``429`` is waited out and retried, up to :data:`RATE_LIMIT_RETRIES` times with
  a doubling wait from :data:`RATE_LIMIT_BACKOFF`, before it raises like any other
  failure. Chat refuses a throttled write before taking it, so the retry cannot
  double-post — and every caller's policy wants the post to land if it can.

The wait holds the lock on purpose: a second thread posting meanwhile would only
spend the same quota.

:meth:`ChatClient.update_cards` is spaced like a create but never waits a ``429``
out: it redraws a progress card, the next redraw replaces it anyway, and a wait
here would hold the lock an answer is queued behind.

Threading
---------
Every message is created with
``messageReplyOption='REPLY_MESSAGE_FALLBACK_TO_NEW_THREAD'`` plus the inbound
thread's name, so a reply lands in the thread the question was asked in — and
still lands, in a new thread, if that thread is gone by the time the answer is
ready. The option is not optional: without it an unknown thread name is a hard
error, which for a long-running agent turn is a dropped answer.

Chunking
--------
Chat rejects a message body over :data:`MAX_CHARS` characters, and an agent
answer routinely exceeds it, so one answer travels as several threaded messages.
The splitting itself is channel-agnostic and lives in
:mod:`osprey.bridges.core.text`; what stays here is Chat's ceiling — :func:`chunk_text`
is a wrapper that supplies :data:`MAX_CHARS` as the default the core function
deliberately refuses to pick. It is a pure function the ops layer calls; this
class never chunks on its own, because which chunk carries the ``cardsV2``
payload is the ops layer's decision.

Google imports
--------------
``googleapiclient`` and ``google-auth`` ship in the optional ``gchat`` extra, so
they are imported **inside** :func:`build_chat_service` and nowhere else. Importing
this module — and driving :class:`ChatClient` over an injected service — therefore
needs no Google library installed at all, which is what lets the adapter's whole
unit suite run in an environment without the extra.
"""

from __future__ import annotations

import logging
import threading
import time
from typing import Any

from ..core.errors import UndeliverableError
from ..core.text import chunk_text as _core_chunk_text
from .config import GoogleChatBridgeConfig
from .formatting import CHAT_MENTION_RE

logger = logging.getLogger(__name__)

SA_SCOPES: tuple[str, ...] = ("https://www.googleapis.com/auth/chat.bot",)
"""OAuth scope the service account authenticates with.

``chat.bot`` is "act as the app": messages appear as sent by the Osprey Chat app
rather than by a user, and it is also the credential ``spaces.messages.get``
answers a full message snapshot to, and ``spaces.members.list`` answers a space's
members to. The bridge holds no user OAuth token, so this is the only identity it
ever posts or reads as."""

MAX_CHARS = 4096
"""Chat's hard per-message character limit, and therefore :func:`chunk_text`'s
default ceiling. A body over it is rejected outright — not truncated — so the
splitting is what makes a long answer deliverable at all."""

REPLY_OPTION = "REPLY_MESSAGE_FALLBACK_TO_NEW_THREAD"

WRITE_INTERVAL = 1.0
"""Least time, in seconds, between two message creates: Chat's per-space write quota."""

RATE_LIMIT_RETRIES = 5
"""How many times a ``429`` is waited out before it raises."""

RATE_LIMIT_BACKOFF = 2.0
"""The first wait after a ``429``, in seconds; it doubles per retry (2, 4, 8, 16, 32)."""

# Indirections the tests replace, so pacing and backoff are observable without waiting.
_sleep = time.sleep
_clock = time.monotonic
"""``messageReplyOption`` for every create: reply into the named thread, and fall
back to opening a new thread if that thread no longer exists. The fallback is the
load-bearing half — an agent turn can outlive the thread it was asked in, and the
alternative to a new thread is an error and a silently dropped answer."""


def build_chat_service(cfg: GoogleChatBridgeConfig) -> Any:
    """Build an authenticated Chat v1 service from the configured service-account key.

    The default factory :class:`ChatClient` falls back to when no service is
    injected. Both Google imports are function-local: see the module docstring —
    they live in the optional ``gchat`` extra, and nothing else in this module may
    depend on them being installed.

    Args:
        cfg: Bridge config supplying ``sa_key``, the path to the service-account
            JSON key. Presence of that path is :meth:`GoogleChatBridgeConfig.require_startup`'s
            check, not this function's — an unset key surfaces here as the file
            error it is.

    Returns:
        The ``googleapiclient`` discovery service, whose ``spaces().messages()``
        surface is all this module uses.

    Raises:
        ImportError: If the ``gchat`` extra is not installed.
        OSError: If the key file cannot be read.
        ValueError: If the key file is not a usable service-account key.
    """
    from google.oauth2 import service_account
    from googleapiclient.discovery import build

    credentials = service_account.Credentials.from_service_account_file(
        cfg.sa_key, scopes=list(SA_SCOPES)
    )
    # cache_discovery=False: the on-disk discovery cache wants a writable home
    # directory the container does not promise, and its absence is a warning on
    # every build otherwise. The document is fetched per process instead.
    return build("chat", "v1", credentials=credentials, cache_discovery=False)


def chunk_text(text: str, limit: int = MAX_CHARS) -> list[str]:
    """Split ``text`` for Chat, defaulting to :data:`MAX_CHARS` per chunk.

    A wrapper over :func:`osprey.bridges.core.text.chunk_text`, which owns the
    splitting rules — the limit, the preference for newline boundaries, and keeping
    a ``` fenced block whole. The core function requires a ``limit`` because the
    ceiling is a property of the channel; this supplies Chat's, and names Chat's
    rendered mention (``<users/…>``) as a span to keep whole, so a mention is never
    split across two messages. The ops layer can call it bare.

    Args:
        text: The message text, already transformed for Chat by the caller.
        limit: Maximum characters per chunk. Defaults to :data:`MAX_CHARS`.

    Returns:
        The chunks in order, none of them empty; empty for input that is empty or
        nothing but newlines. See the core function for the full contract.

    Raises:
        ValueError: If ``limit`` is not positive.
    """
    return _core_chunk_text(text, limit, keep_whole=CHAT_MENTION_RE)


def _permanent_refusal(exc: BaseException) -> str | None:
    r"""Chat's reason when ``exc`` says the destination is closed to the app for good,
    else ``None``.

    Reads the two attributes ``googleapiclient.errors.HttpError`` carries — ``resp.status``
    and the parsed ``reason`` — by duck typing, so the check needs no Google import (the
    module's whole point, see its docstring) and any transport error without them is
    simply not a refusal. A ``404`` is one whatever it says: the space is gone. A ``403``
    is one only when Chat says the app is not a member — the other ``403``\ s (scope,
    disabled API) are bridge-wide and clear for every destination at once.
    """
    status = getattr(getattr(exc, "resp", None), "status", None)
    reason = getattr(exc, "reason", None)
    reason = reason if isinstance(reason, str) and reason else str(exc)
    if status == 404:
        return reason
    if status == 403 and "not a member" in reason.lower():
        return reason
    return None


def _rate_limited(exc: BaseException) -> bool:
    """Whether ``exc`` is Chat's quota refusal, read by duck typing like
    :func:`_permanent_refusal`."""
    return getattr(getattr(exc, "resp", None), "status", None) == 429


class ChatClient:
    """The Chat v1 ``spaces.messages`` calls the bridge makes, over one service.

    Thread-safe: the engine may invoke the ops members concurrently (the retry
    drain runs alongside live ingestion), and ``googleapiclient``'s transport is
    not documented as thread-safe, so the HTTP leg of every call is serialized
    behind one lock. Serializing costs nothing here — an answer is a handful of
    messages, posted in sequence anyway — and the alternative is two threads
    sharing one connection.
    """

    def __init__(self, cfg: GoogleChatBridgeConfig, service: Any | None = None) -> None:
        """Wire the client to a Chat service.

        Args:
            cfg: The bridge config. Used only to build the default service; nothing
                is read from it afterwards, so an injected service makes the config
                irrelevant to every call.
            service: Service to use instead of building one. Tests pass a mock (or
                the e2e fake's discovery stand-in) and thereby need no Google
                library at all; the wiring passes whatever its injected factory
                returned. ``None`` builds the real one via
                :func:`build_chat_service`.
        """
        self._service: Any = build_chat_service(cfg) if service is None else service
        self._lock = threading.Lock()
        self._last_write: float | None = None

    def _execute(self, request: Any, *, write: bool = False, patient: bool = True) -> Any:
        """Run one built request's HTTP leg under the shared lock.

        A ``429`` is waited out and retried (see the module's `Rate limits`_); every
        other failure surfaces on the first attempt.

        Args:
            request: A ``googleapiclient`` request object, already built off the
                service (building is local model lookup and needs no lock).
            write: The request writes a message, so it is spaced at least
                :data:`WRITE_INTERVAL` after the previous one.
            patient: Whether a ``429`` is waited out. ``False`` raises it at once.

        Returns:
            Whatever the API answered, undecoded by us.

        Raises:
            UndeliverableError: If Chat refused the destination permanently (see the
                module docstring); the transport's error is the cause.
            Exception: Anything else the transport raises, unchanged — callers own
                the policy — including a ``429`` that outlasted every retry.
        """
        with self._lock:
            for attempt in range(RATE_LIMIT_RETRIES + 1):
                # A retry follows a backoff at least as long as the interval already.
                if write and attempt == 0 and self._last_write is not None:
                    wait = WRITE_INTERVAL - (_clock() - self._last_write)
                    if wait > 0:
                        _sleep(wait)
                try:
                    return request.execute()
                except Exception as exc:
                    if patient and _rate_limited(exc) and attempt < RATE_LIMIT_RETRIES:
                        delay = RATE_LIMIT_BACKOFF * 2**attempt
                        logger.warning("chat rate limit hit; retrying in %.0fs", delay)
                        _sleep(delay)
                        continue
                    refusal = _permanent_refusal(exc)
                    if refusal is None:
                        raise
                    raise UndeliverableError(refusal) from exc
                finally:
                    if write:
                        self._last_write = _clock()
            raise AssertionError("unreachable: the last attempt returns or raises")

    def create_message(
        self,
        space: str,
        thread: str | None,
        text: str,
        *,
        cards: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """Create one message in ``space``, threaded under ``thread``.

        Posts with :data:`REPLY_OPTION`, so the message joins the named thread or
        opens a new one if that thread is gone. Nothing is chunked here: ``text``
        is sent as one body, and a body over :data:`MAX_CHARS` is rejected by Chat
        — run it through :func:`chunk_text` first.

        Args:
            space: Space resource name (``spaces/AAAA``) to post into.
            thread: Thread resource name to reply under. ``None`` (or empty) omits
                the thread from the body, which starts a new thread.
            text: The message body, sent verbatim. Any Markdown-to-Chat transform
                is the caller's, applied to its own copy.
            cards: ``cardsV2`` entries to attach (images, document buttons). Omitted
                from the body when ``None`` or empty, which is byte-identical to a
                text-only post.

        Returns:
            The created ``Message`` resource. An empty dict if the service answered
            something that is not a message object — the message still landed, there
            is simply nothing to report about it.

        Raises:
            Exception: Whatever the Chat transport raises (typically
                ``googleapiclient.errors.HttpError``). Never swallowed: the ops
                layer decides, per outcome, whether a lost message must raise.
        """
        body: dict[str, Any] = {"text": text}
        if cards:
            body["cardsV2"] = list(cards)
        if thread:
            body["thread"] = {"name": thread}
        response = self._execute(
            self._service.spaces()
            .messages()
            .create(parent=space, messageReplyOption=REPLY_OPTION, body=body),
            write=True,
        )
        return response if isinstance(response, dict) else {}

    def update_cards(self, name: str, cards: list[dict[str, Any]]) -> None:
        """Replace the ``cardsV2`` of the message ``name``, leaving its text as posted.

        A patch with ``updateMask=cardsV2``, which the app may make on a message it
        posted itself under the ``chat.bot`` authentication every other call uses.

        Args:
            name: Message resource name (``spaces/AAAA/messages/BBBB``).
            cards: The ``cardsV2`` entries the message carries from now on.

        Raises:
            Exception: Whatever the Chat transport raises, a ``429`` included, on the
                first attempt. Never swallowed: the caller owns the policy.
        """
        self._execute(
            self._service.spaces()
            .messages()
            .patch(name=name, updateMask="cardsV2", body={"cardsV2": list(cards)}),
            write=True,
            patient=False,
        )

    def get_message(self, name: str) -> dict[str, Any] | None:
        """Fetch one ``Message`` resource by name, or ``None`` on any failure.

        The quote-reply fallback: when a Chat event carries no usable quoted-message
        snapshot, the reply-context path re-reads the quoted message here and parses
        the metadata off this fuller view instead.

        The only guarded call on this class, and only because reply context is pure
        enrichment — a Chat hiccup degrades to answering the question without the
        quoted text, which is far better than failing the answer over it.

        Args:
            name: Message resource name (``spaces/AAAA/messages/BBBB``).

        Returns:
            The message resource, or ``None`` if the call failed or answered
            something that is not a message object.
        """
        try:
            body = self._execute(self._service.spaces().messages().get(name=name))
        except Exception:
            logger.warning("messages.get failed for %s; no reply context", name, exc_info=True)
            return None
        return body if isinstance(body, dict) else None

    def list_members(self, space: str, *, limit: int) -> tuple[list[dict[str, Any]], bool]:
        """List up to ``limit`` memberships of ``space``, following the page token.

        Pages with ``pageSize=min(limit, 100)``, collecting each page's
        ``memberships`` (a list of dicts; anything else counts as an empty page with
        no token). Stops when the token is absent, when a token repeats (a looping
        server), or when ``limit`` memberships are collected.

        Args:
            space: Space resource name (``spaces/AAAA``).
            limit: The most memberships to return.

        Returns:
            ``(memberships, more)``: at most ``limit`` membership resources, and
            whether the listing stopped on ``limit`` with more left to read.

        Raises:
            Exception: Whatever the Chat transport raises. Never swallowed: the
                caller owns the policy.
        """
        memberships: list[dict[str, Any]] = []
        token: str | None = None
        seen_tokens: set[str] = set()
        while True:
            params: dict[str, Any] = {"parent": space, "pageSize": min(limit, 100)}
            if token:
                params["pageToken"] = token
            page = self._execute(self._service.spaces().members().list(**params))
            if not isinstance(page, dict):
                page = {}
            items = page.get("memberships")
            if isinstance(items, list):
                memberships.extend(item for item in items if isinstance(item, dict))
            next_token = page.get("nextPageToken")
            token = next_token if isinstance(next_token, str) and next_token else None
            if len(memberships) >= limit:
                return memberships[:limit], len(memberships) > limit or token is not None
            if token is None or token in seen_tokens:
                return memberships, False
            seen_tokens.add(token)
