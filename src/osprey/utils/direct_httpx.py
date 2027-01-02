"""``httpx`` clients for the services of this deployment."""

from __future__ import annotations

from typing import Any

import httpx


class DirectClient(httpx.Client):
    """An ``httpx.Client`` that never goes through a proxy.

    ``httpx`` takes a proxy from the environment unless told otherwise, and hands
    it the whole request. The services of a deployment are on this host or its
    container network; a request to one may carry a credential, and its answer may
    be what a person approves by.

    ``trust_env=False`` alone would also drop ``SSL_CERT_FILE`` and
    ``SSL_CERT_DIR``, by which a deployment names its site's certificate authority,
    so the certificates are read from the environment here.

    Args:
        options: The other options of ``httpx.Client``.
    """

    def __init__(self, **options: Any) -> None:
        super().__init__(trust_env=False, verify=httpx.create_ssl_context(), **options)


class DirectAsyncClient(httpx.AsyncClient):
    """:class:`DirectClient` for ``httpx.AsyncClient``."""

    def __init__(self, **options: Any) -> None:
        super().__init__(trust_env=False, verify=httpx.create_ssl_context(), **options)
