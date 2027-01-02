"""Open an HTTP request to a service of this deployment with the standard library."""

from __future__ import annotations

import functools
import urllib.request
from typing import Any


@functools.cache
def _opener() -> urllib.request.OpenerDirector:
    """Built at the first request, as ``urlopen`` builds its own: an opener reads
    ``SSL_CERT_FILE`` and ``SSL_CERT_DIR`` when it is built."""
    return urllib.request.build_opener(urllib.request.ProxyHandler({}))


def open_direct(request: urllib.request.Request, *, timeout: float) -> Any:
    """``urllib.request.urlopen`` that never goes through a proxy.

    :class:`osprey.utils.direct_httpx.DirectClient` says why, for ``httpx``.
    """
    return _opener().open(request, timeout=timeout)
