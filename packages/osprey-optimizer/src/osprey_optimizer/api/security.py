"""The deployment's gate on what a caller may make the optimizer do.

**The launch token.** The routes that move hardware, the ones that create,
change, copy or delete an environment (it names the channels a run writes and
their ranges), and the one that accepts code (a pickled surrogate model is
executed when it is loaded), require the ``X-Launch-Token`` header to match
``OPTIMIZER_LAUNCH_TOKEN``. The gate fails closed: with no token configured
those routes answer 503 rather than run for anyone. Routes that only read, and
the ones that stop motion (pause, cancel), are not gated: stopping a run must
never wait on a credential.

Drafts are open: a draft write reads setpoints, never writes them. A start
names the draft revision its caller was shown, which holds only if the
token-holding relay forwards the revision it actually displayed; the revision
covers the config, and with it the environment revision the config records, but
not the contents of a model file it names.
"""

from __future__ import annotations

import os
import secrets

from fastapi import Header, HTTPException, status

LAUNCH_TOKEN_ENV = "OPTIMIZER_LAUNCH_TOKEN"  # noqa: S105 -- names an environment variable, holds no secret
LAUNCH_TOKEN_HEADER = "X-Launch-Token"  # noqa: S105 -- names a header, holds no secret


def launch_token_refusal(presented: str) -> HTTPException | None:
    """Why *presented* does not arm a gated route, or ``None`` when it does.

    503 with no token configured, 403 unless it matches. Compared as bytes in
    constant time: a header is decoded as latin-1, and ``compare_digest``
    refuses a non-ASCII ``str``. Neither detail ever echoes a token.
    """
    expected = os.environ.get(LAUNCH_TOKEN_ENV)
    if not expected:
        return HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"launch disabled: {LAUNCH_TOKEN_ENV} is not configured",
        )
    if not secrets.compare_digest(presented.encode(), expected.encode()):
        return HTTPException(
            status_code=status.HTTP_403_FORBIDDEN, detail="invalid or missing launch token"
        )
    return None


def require_launch_token(
    x_launch_token: str = Header(default="", alias=LAUNCH_TOKEN_HEADER),
) -> None:
    """The route dependency over :func:`launch_token_refusal`."""
    refusal = launch_token_refusal(x_launch_token)
    if refusal is not None:
        raise refusal
