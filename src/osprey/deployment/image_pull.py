"""Run a step that pulls images, again when the registry failed in passing.

``compose up`` and ``compose pull`` fetch every image the host lacks, an image
build fetches its base image, and one registry answer of ``502 Bad Gateway``
fails the whole step. :func:`run_pulling` runs such a step again, a bounded
number of times, when its captured output shows a registry or the link to it
failing in a way that passes by itself: a 5xx answer, a TLS handshake or
connection that timed out, a connection the other side reset. Any other
failure is raised as it happened, at once: an image that does not exist,
access that is denied and a rate limit do not get better within a minute.

Each of these steps is safe to repeat. ``compose up -d`` reconciles the project
against what is already there, so the containers an earlier attempt started
are left running, and the layers any attempt fetched or built are on the host.
"""

from __future__ import annotations

import logging
import re
import time
from collections.abc import Callable, Sequence

from osprey.deployment.errors import CapturedProcessError, CapturedProcessTimeout

logger = logging.getLogger(__name__)

#: Seconds waited before each further attempt; its length is the number of
#: further attempts. A registry's bad minute is over within these, and a
#: registry that is down fails the step half a minute later than it would have.
PULL_RETRY_DELAYS_S: tuple[float, ...] = (5.0, 20.0)

#: What a runtime prints when a registry, or the link to it, failed in passing.
#: Each alternative is a message of the runtime's own registry client, so a
#: status code or a timeout in any other line of the output does not match:
#:
#: * ``unexpected status from HEAD request to https://...: 502 Bad Gateway``
#:   (Docker with the containerd image store);
#: * ``received unexpected HTTP status: 503 Service Unavailable`` (Docker's
#:   classic store, and podman);
#: * ``net/http: TLS handshake timeout`` and ``net/http: request canceled
#:   while waiting for connection`` (no answer in time);
#: * ``dial tcp 3.94.224.37:443: i/o timeout`` and ``read tcp ...: read:
#:   connection reset by peer`` (the connection itself).
#:
#: Not here, on purpose: ``manifest unknown`` and ``not found`` (no such
#: image), ``denied`` and ``unauthorized`` (access), ``toomanyrequests`` (a
#: rate limit lasts hours) and ``no such host`` (a registry name nothing
#: resolves).
_TRANSIENT_PULL_FAILURE = re.compile(
    rb"unexpected status from (?:HEAD|GET) request to \S+ 5\d\d "
    rb"|received unexpected HTTP status: 5\d\d "
    rb"|net/http: TLS handshake timeout"
    rb"|net/http: request canceled while waiting for connection"
    rb"|(?:dial|read) tcp [^\n]*(?:i/o timeout|connection reset by peer)"
)


def _transient_pull_failure(error: CapturedProcessError) -> str | None:
    """The line of *error*'s captured output that shows a passing registry failure, if any."""
    if isinstance(error, CapturedProcessTimeout) or error.spool_path is None:
        # A step stopped at its time limit was not failed by the registry, and
        # under --verbose the output went to the terminal, not to a file.
        return None
    try:
        output = error.spool_path.read_bytes()
    except OSError:
        return None
    for line in output.splitlines():
        if _TRANSIENT_PULL_FAILURE.search(line):
            return line.decode("utf-8", errors="replace").strip()
    return None


def run_pulling(
    cmd: Sequence[str],
    run: Callable[[list[str]], object],
    *,
    sleep: Callable[[float], None] = time.sleep,
) -> None:
    """Run the image-pulling step *cmd* through *run*, again after a passing registry failure.

    *run* runs one argv, raising :class:`CapturedProcessError` when it fails
    (:func:`osprey.deployment.subprocess_capture.run_captured`). A step whose
    output shows a passing registry failure runs again after each of
    :data:`PULL_RETRY_DELAYS_S`; the last attempt's failure is the one raised,
    as it happened. Any other failure is raised at once.

    :param cmd: The ``compose up -d``, ``compose pull`` or image build argv,
        handed to *run* on every attempt.
    :param run: Runs one argv.
    :param sleep: Waits between attempts.
    """
    for delay in PULL_RETRY_DELAYS_S:
        try:
            run(list(cmd))
            return
        except CapturedProcessError as error:
            failure = _transient_pull_failure(error)
            if failure is None:
                raise
            logger.warning(
                "An image registry failed in passing (%s); trying again in %g s. "
                "The failed attempt's output: %s",
                failure,
                delay,
                error.spool_path,
            )
        sleep(delay)
    run(list(cmd))
