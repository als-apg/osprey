"""Who started a session on a shared web-terminal login, as the agent is told.

A person's own login needs nothing from this module: the render sets
``OSPREY_TERMINAL_PERSON`` (and, when the roster sets one, the one-line
``OSPREY_TERMINAL_DESCRIPTION``) on that person's container, and the
panels-context SessionStart hook names them from there.

A shared login is opened by several people, so the person is a fact of the
request, not of the container. The render gives such a login
:data:`OPENERS_ENV`: the roster's people, each keyed by a digest of the subject
the auth sidecar forwards when that person signs in (:func:`opener_key`). The
digest keeps the subjects themselves, which may be mail addresses, out of the
container's environment. On a deployment whose sign-in forwards nobody the
table is empty, and its presence alone says the login is shared.

At every spawn of an agent on a shared login, the web terminal looks the
forwarded subject of the starting request up in that table and stamps the
result, :data:`SIGNED_IN_ENV`, into the agent's environment
(:func:`signed_in_env`). The value names roster facts only: the subject is
used for the look-up and never reaches the agent, so a person the roster does
not know is named as not known, not by whatever the sign-in asserted.

The note is information for the agent and grants nothing. Every decision about
what a session may do is taken from the login and the sidecar's role, as before.

This module is imported by the deployment renderer as well as by the web
terminal, so its top level stays standard library only.
"""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Iterable, Mapping
from typing import Any

#: The login this container serves: the roster entry's ``name``.
TERMINAL_USER_ENV = "OSPREY_TERMINAL_USER"

#: The login's ``display_name``, which is also the window title.
DISPLAY_NAME_ENV = "OSPREY_WEB_APP_NAME"

#: On a shared login only: the roster's people, keyed by :func:`opener_key`.
OPENERS_ENV = "OSPREY_TERMINAL_OPENERS"

#: Stamped into the agent's environment at spawn on a shared login, as JSON.
SIGNED_IN_ENV = "OSPREY_SIGNED_IN"

#: The roster facts a person is described by, in the order they are carried.
_PERSON_FIELDS = ("name", "display_name", "description")


def opener_key(subject: str) -> str:
    """The key a person is listed under in :data:`OPENERS_ENV`.

    The SHA-256 hex digest of the subject the sidecar forwards for that person,
    in the spelling it forwards it (the roster name under ``password``, the
    canonical ``oidc_subject`` under ``oidc``).
    """
    return hashlib.sha256(subject.encode("utf-8")).hexdigest()


def _person(entry: Mapping[str, Any]) -> dict[str, str]:
    """The roster facts of *entry*: its name, and the other fields when set."""
    person: dict[str, str] = {}
    for field in _PERSON_FIELDS:
        value = entry.get(field)
        if isinstance(value, str) and value.strip():
            person[field] = value.strip()
    return person


def openers_value(people: Iterable[tuple[str, Mapping[str, Any]]]) -> str:
    """The :data:`OPENERS_ENV` value for *people*, as the render writes it.

    Args:
        people: ``(subject, entry)`` pairs: the subject the sidecar forwards for
            the person, and the person's roster entry.

    Returns:
        Compact JSON, ``{opener_key(subject): {"name", "display_name"?,
        "description"?}}``, keys sorted so the value is stable across renders.
    """
    table = {opener_key(subject): _person(entry) for subject, entry in people}
    return json.dumps(table, sort_keys=True, separators=(",", ":"))


def _environ_login(environ: Mapping[str, str]) -> dict[str, str] | None:
    """The shared login's name and display name, from the container's environment."""
    name = (environ.get(TERMINAL_USER_ENV) or "").strip()
    if not name:
        return None
    return _person({"name": name, "display_name": environ.get(DISPLAY_NAME_ENV)})


def _openers(environ: Mapping[str, str]) -> dict[str, Any] | None:
    """The shared login's table of people, or ``None`` on a person's own login."""
    raw = environ.get(OPENERS_ENV)
    if raw is None:
        return None
    try:
        table = json.loads(raw)
    except ValueError:
        return {}
    return table if isinstance(table, dict) else {}


def signed_in(
    headers: Mapping[str, str] | None, environ: Mapping[str, str] | None = None
) -> dict[str, Any] | None:
    """Who started a session on a shared login, from the request's *headers*.

    Args:
        headers: The request's headers (a Starlette ``Headers`` or a mapping of
            lower-cased names). ``None`` when the session was not started by a
            request.
        environ: The container's environment; ``os.environ`` when omitted.

    Returns:
        ``None`` on any login that is not shared: a person's own login, which
        the render describes in its environment, and a container outside the
        roster. On a shared login ``{"login": {...}, "person": {...} | None}``:
        ``login`` holds the shared login's ``name`` and, when set, its
        ``display_name``; ``person`` holds the matching roster person's
        ``name`` and, when the roster sets them, ``display_name`` and
        ``description``, or is ``None`` when no roster person matches.
    """
    env = os.environ if environ is None else environ
    openers = _openers(env)
    if openers is None:
        return None
    login = _environ_login(env)
    if login is None:
        return None
    person = None
    if headers is not None:
        # The one decoder of the forwarded identity headers, imported here so
        # the renderer, which imports this module, does not load the web stack.
        from osprey.interfaces.common_middleware import forwarded_identity

        subject = forwarded_identity(headers).subject
        match = openers.get(opener_key(subject)) if subject else None
        if isinstance(match, dict):
            person = _person(match) or None
    return {"login": login, "person": person}


def signed_in_env(
    headers: Mapping[str, str] | None, environ: Mapping[str, str] | None = None
) -> dict[str, str]:
    """``{SIGNED_IN_ENV: <json>}`` for an agent's spawn on a shared login, else ``{}``."""
    value = signed_in(headers, environ)
    if value is None:
        return {}
    return {SIGNED_IN_ENV: json.dumps(value, sort_keys=True, separators=(",", ":"))}
