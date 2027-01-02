"""Open an HTTP request to a server of this deployment with the standard library."""

from __future__ import annotations

import urllib.request
from typing import Any

_DIRECT = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def open_direct(request: urllib.request.Request, *, timeout: float) -> Any:
    """``urllib.request.urlopen`` that never goes through a proxy.

    ``urlopen`` takes a proxy from the environment, and hands it the whole request.
    The servers of a deployment are on this host or its container network, as for the
    ``httpx`` clients that reach them with ``trust_env=False``, and a request to one
    may carry a credential.
    """
    return _DIRECT.open(request, timeout=timeout)
