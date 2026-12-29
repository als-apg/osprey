"""How a reader reaches a web service, and why it can only read.

A service answers its reads on the same address as its writes, so
:class:`HttpReader` sends three requests and no other: a ``GET``, a ``POST`` of a
query to ``/search``, and a ``POST`` of a list of names to ``/data/getDataAtTime`` or
``/bpl/filterArchivedPVs``, which only read. Those two are fixed here, so no caller
can post to a route that writes. None of the three follows a redirect, so a login
stays with the service it is for.
"""

from __future__ import annotations

import asyncio
import base64
import re
from collections.abc import Mapping, Sequence
from typing import Annotated, TypeVar
from urllib.parse import quote

import httpx
from pydantic import AfterValidator, Field, TypeAdapter, ValidationError

from osprey_connectors.v2.record import ForeignRecord, Record
from osprey_connectors.v2.service import (
    CaBundle,
    EnvName,
    Unavailable,
    read_secret,
    tls_context,
)

__all__ = [
    "HttpReader",
    "HttpService",
    "NotFound",
    "PasswordLogin",
    "TokenLogin",
    "authorization",
]

#: A reply is one record of the service's, a list or a mapping of them, or a list of names.
_ReplyT = TypeVar(
    "_ReplyT",
    bound=ForeignRecord | tuple[ForeignRecord, ...] | Mapping[str, ForeignRecord] | tuple[str, ...],
)

#: The routes :meth:`HttpReader.ask` posts to. Both belong to the EPICS
#: Archiver Appliance's retrieval service. They only read: they are a ``POST`` because
#: a long list of names does not fit in an address.
_NAME_ROUTES = frozenset({"data/getDataAtTime", "bpl/filterArchivedPVs"})

#: The largest reply read: a deadline does not bound memory on a fast link.
_MAX_REPLY_BYTES = 64 * 1024 * 1024

#: What no path segment holds, since a server may decode it before it splits the path.
_UNSAFE_IN_SEGMENT = re.compile(r"[/\\\x00-\x1f\x7f]")


def _service_url(url: str) -> str:
    try:
        parsed = httpx.URL(url)
    except httpx.InvalidURL as e:
        raise ValueError(f"not a url: {e}") from None
    if parsed.scheme not in ("http", "https") or not parsed.host:
        raise ValueError("must be an http or https url")
    if parsed.port is not None and parsed.port > 65535:
        raise ValueError(f"port {parsed.port} is above 65535")
    if parsed.userinfo:
        raise ValueError("a url carries no login: name it under auth")
    if "?" in url or "#" in url:
        raise ValueError("must not carry a query or fragment")
    return url.rstrip("/")


class TokenLogin(Record):
    """A bearer token."""

    token_env: EnvName


class PasswordLogin(Record):
    """A user and password, sent as HTTP Basic."""

    username: Annotated[str, Field(pattern=r"^[^:]+$")]
    password_env: EnvName


class HttpService(Record):
    """Where a web service is and how to log in to it.

    ``ca_bundle`` is the one CA file trusted for this service, in place of the
    system's. Nothing turns certificate verification off.
    """

    url: Annotated[str, AfterValidator(_service_url)]
    auth: TokenLogin | PasswordLogin | None = None
    ca_bundle: CaBundle | None = None


class NotFound(Unavailable):
    """The service says there is nothing at the address asked for, which is HTTP 404.

    A wrong address reads the same, so only a reader that rules that out can take it
    for "there is no such thing".
    """


class HttpReader:
    """Read a web service that answers JSON.

    Building one opens no connection. It reads the login's variable and the CA
    file, so a deployment that lacks either fails here, not at the first read.

    Every read ends within its *deadline* seconds. It returns the reply as the
    record asked for, a ``tuple`` for a list, a ``dict`` for a mapping, or
    :class:`Unavailable` when the service gave no such reply.

    Raises:
        ValueError: The login's variable holds no usable secret, or the CA file
            cannot be loaded.
    """

    def __init__(self, service: HttpService) -> None:
        self._url = service.url
        self._headers = authorization(service.auth)
        self._tls = tls_context(service.ca_bundle)

    async def get(
        self,
        *path: str,
        reply: type[_ReplyT],
        params: Mapping[str, str | Sequence[str]] | None = None,
        deadline: float,
    ) -> _ReplyT | Unavailable:
        """What the service answers at *path*, one string per segment, sent as given.

        Raises:
            ValueError: A segment is empty, a dot segment, or holds a slash or a
                control character, so it would not name one thing under the path.
        """
        for segment in path:
            if segment in ("", ".", "..") or _UNSAFE_IN_SEGMENT.search(segment):
                raise ValueError(f"{segment!r} is not one path segment")
        url = f"{self._url}/{'/'.join(quote(segment, safe='') for segment in path)}"
        return await self._read("GET", url, reply, deadline, params=params)

    async def search(
        self, query: Mapping[str, object], *, reply: type[_ReplyT], deadline: float
    ) -> _ReplyT | Unavailable:
        """What the service's ``/search`` answers to *query*."""
        return await self._read("POST", f"{self._url}/search", reply, deadline, query=query)

    async def ask(
        self,
        route: str,
        names: Sequence[str],
        *,
        reply: type[_ReplyT],
        params: Mapping[str, str | Sequence[str]] | None = None,
        deadline: float,
    ) -> _ReplyT | Unavailable:
        """What the service answers about *names* at *route*.

        Raises:
            ValueError: *route* is not ``data/getDataAtTime`` or ``bpl/filterArchivedPVs``.
        """
        if route not in _NAME_ROUTES:
            raise ValueError(f"{route!r} is not a route that only reads: {sorted(_NAME_ROUTES)}")
        url = f"{self._url}/{route}"
        return await self._read("POST", url, reply, deadline, params=params, query=names)

    async def _read(
        self,
        method: str,
        url: str,
        reply: type[_ReplyT],
        deadline: float,
        *,
        params: Mapping[str, str | Sequence[str]] | None = None,
        query: Mapping[str, object] | Sequence[str] | None = None,
    ) -> _ReplyT | Unavailable:
        body = bytearray()
        try:
            async with (
                asyncio.timeout(deadline),
                httpx.AsyncClient(verify=self._tls, timeout=None) as client,
                client.stream(
                    method, url, params=params, json=query, headers=self._headers
                ) as response,
            ):
                async for chunk in response.aiter_bytes():
                    body += chunk
                    if len(body) > _MAX_REPLY_BYTES:
                        return Unavailable(reason="answered more than 64 MiB")
        except TimeoutError:
            return Unavailable(reason=f"no answer within {deadline:g} s")
        except httpx.HTTPError as e:
            return Unavailable(reason=f"could not reach the service: {str(e) or type(e).__name__}")

        # No JSON starts with "<": a page with a success status is a proxy's login.
        if response.is_redirect or (response.is_success and body.lstrip().startswith(b"<")):
            return Unavailable(reason="answered with a login page, not data: a proxy is in front")
        if response.status_code == 404:
            return NotFound(reason="answered HTTP 404")
        if not response.is_success:
            return Unavailable(reason=f"answered HTTP {response.status_code}")
        try:
            return TypeAdapter(reply).validate_json(bytes(body))
        except ValidationError as e:
            first = e.errors()[0]
            where = ".".join(map(str, first["loc"])) or "the reply"
            return Unavailable(reason=f"malformed response: {where}: {first['msg']}")


def authorization(login: TokenLogin | PasswordLogin | None) -> dict[str, str]:
    """The header that carries *login*, or none.

    Raises:
        ValueError: Its variable holds no usable secret.
    """
    if login is None:
        return {}
    if isinstance(login, PasswordLogin):
        pair = f"{login.username}:{read_secret(login.password_env)}".encode()
        return {"Authorization": f"Basic {base64.b64encode(pair).decode()}"}
    token = read_secret(login.token_env)
    # A header holds no other text, and the error for one would quote it.
    if not re.fullmatch(r"[!-~]+", token):
        raise ValueError(f"environment variable {login.token_env} does not hold a token")
    return {"Authorization": f"Bearer {token}"}
