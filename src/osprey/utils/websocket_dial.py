"""Open a WebSocket to a server of this deployment."""

from __future__ import annotations

from typing import Any

from websockets.asyncio.client import connect


class DirectConnect(connect):
    """A WebSocket handshake that never goes through a proxy.

    ``websockets`` takes a proxy from the environment unless told otherwise. The
    servers of a deployment are on this host or its container network, as for the
    HTTP clients that reach them with ``trust_env=False``, and a proxy that grants
    the tunnel reads every credential in the handshake.

    Args:
        uri: The address to dial.
        follow_redirects: Whether to follow a redirect, which is sent the same
            headers wherever it points. ``False`` for a handshake that carries a
            credential; the redirect then surfaces as the exception it raised.
        options: The other options of ``websockets.asyncio.client.connect``.
    """

    def __init__(self, uri: str, *, follow_redirects: bool, **options: Any) -> None:
        super().__init__(uri, proxy=None, **options)
        self._follow_redirects = follow_redirects

    def process_redirect(self, exc: Exception) -> Exception | str:
        """The address to dial next, or *exc* when the redirect is not followed."""
        return super().process_redirect(exc) if self._follow_redirects else exc
