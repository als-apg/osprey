"""The terminal's own server-side calls to a door service.

A door service is a separate process declared as a panel (change proposals, live
switches) that admits a terminal by the credentials the panel proxy injects: the
terminal secret, the panel's launch credential and the owner this process names.
:func:`call_door_service` makes one such call on behalf of a route of this terminal,
resolving and vetting the backend exactly as the proxy does, so a credential is only
ever sent to a backend that earns it.

A call made for a request the gate admitted on the panel token -- the assistant,
not a person -- is refused before anything leaves this process: the terminal's
credentials speak for the person at the terminal, and the assistant may not borrow
them to reach a door service.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping
from typing import Any

import httpx
from fastapi import Request

from osprey.interfaces.common_middleware import PANEL_ADMISSION_STATE_KEY
from osprey.interfaces.web_terminal.routes.proxy import (
    _backend_earns_credentials,
    _owner_header,
    _panel_auth_header,
    _resolve_panel_url,
    _terminal_secret_header,
)

__all__ = ["Answer", "NoService", "PanelTokenRefused", "Unreachable", "call_door_service"]


class NoService(Exception):
    """No such door service is declared here."""


class Unreachable(Exception):
    """The service did not answer; ``reached`` when the call may have arrived."""

    def __init__(self, reached: bool) -> None:
        super().__init__("the door service did not answer")
        self.reached = reached


class PanelTokenRefused(Exception):
    """The request was admitted on the panel token, so no call was made."""


@dataclasses.dataclass(frozen=True, slots=True)
class Answer:
    """A door service's answer: its status and its JSON body (``None`` when not JSON)."""

    status: int
    body: Any

    @property
    def detail(self) -> Any:
        """The body's ``detail``, or ``None`` when the body is not an object."""
        return self.body.get("detail") if isinstance(self.body, Mapping) else None


def _admitted_on_panel_token(request: Request) -> bool:
    return getattr(request.state, PANEL_ADMISSION_STATE_KEY, False) is True


async def call_door_service(
    request: Request,
    service_name: str,
    method: str,
    path: str,
    payload: Any = None,
    timeout: httpx.Timeout | None = None,
) -> Answer:
    """One call to ``service_name`` with the credentials the panel proxy injects.

    Args:
        request: The terminal request the call is made for.
        service_name: The service's panel id, as the deployment declares it.
        method: The HTTP method.
        path: The path on the service, starting with ``/``.
        payload: The JSON body, if any.
        timeout: The call's timeout; the shared client's default when ``None``.

    Raises:
        PanelTokenRefused: The request was admitted on the panel token.
        NoService: No service of that name is declared here.
        Unreachable: The service is declared but did not answer, or its backend
            does not earn this terminal's credentials.
    """
    if _admitted_on_panel_token(request):
        raise PanelTokenRefused
    url = _resolve_panel_url(request, service_name)
    if not url:
        raise NoService
    client = getattr(request.app.state, "proxy_client", None)
    if client is None or not _backend_earns_credentials(request, service_name, url):
        raise Unreachable(reached=False)
    headers = {
        **_terminal_secret_header(request, service_name, url),
        **_panel_auth_header(request, service_name, url),
        **_owner_header(request, service_name, url),
    }
    extra: dict[str, Any] = {} if timeout is None else {"timeout": timeout}
    try:
        response = await client.request(
            method, url.rstrip("/") + path, json=payload, headers=headers, **extra
        )
    except (httpx.ConnectError, httpx.ConnectTimeout):
        raise Unreachable(reached=False) from None
    except httpx.HTTPError:
        raise Unreachable(reached=True) from None
    try:
        body = response.json()
    except ValueError:
        body = None
    return Answer(response.status_code, body)
