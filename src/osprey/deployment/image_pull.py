"""Run a step that pulls images, again when the registry failed in passing.

``compose up`` and ``compose pull`` fetch every image the host lacks, an image
build fetches its base image, and one registry answer of ``502 Bad Gateway``
fails the whole step. :func:`run_pulling` runs such a step again, a bounded
number of times, when its captured output shows a registry or the link to it
failing in a way that passes by itself: a 5xx answer, a TLS handshake or
connection that timed out, a connection the other side dropped. Any other
failure is raised as it happened, at once: an image that does not exist,
access that is denied and a rate limit do not get better within a minute.

Each of these steps is safe to repeat. ``compose up -d`` reconciles the project
against what is already there, so the containers an earlier attempt started
are left running, and the layers any attempt fetched or built are on the host.

Not run again: a step under ``--verbose``, whose output went to the terminal
and cannot be read here, and an attached ``osprey up``, which hands this
process to compose.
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

#: The least a further attempt of a time-limited step must have left to run
#: in. With less, the step fails on the registry failure it has, which says
#: more than a start stopped at its limit a moment later.
MIN_ATTEMPT_S = 60.0

#: What marks a line of output as a runtime's report of a pull or a resolve
#: that failed, as opposed to anything a build step or a container printed:
#:
#: * ``failed to resolve reference "docker.io/library/redis:7.4-alpine": ...``
#:   (Docker Compose and the daemon, on the containerd image store);
#: * ``failed to resolve source metadata for docker.io/library/python:...``
#:   (BuildKit, for a base image);
#: * ``initializing source docker://python:3.11-slim: ...`` (podman);
#: * ``failed to copy: read tcp ...`` or ``failed to copy: httpReadSeeker: ...``
#:   (containerd, for a layer whose download broke off; it names no image);
#: * a request to a registry's own API, ``https://<host>/v2/...``, which is
#:   how BuildKit's ``#5 ERROR: unexpected status from HEAD request to ...``
#:   and the classic store's ``Get "https://registry-1.docker.io/v2/": ...``
#:   name what failed. The ``/v2/`` directly after the host is the registry
#:   API; a module proxy or a package index has it nowhere or further in.
_PULL_FAILURE_LINE = re.compile(
    rb"failed to resolve reference "
    rb"|failed to resolve source metadata for "
    rb"|initializing source docker://"
    rb"|failed to copy: (?:read tcp |httpReadSeeker: )"
    rb'|https?://[^/\s"]+/v2/'
)

#: On such a line, a cause that passes by itself: a 5xx status, and Go's own
#: texts for a handshake, a connection or a name lookup that timed out, a
#: request that ran out of time, and a connection the other side dropped.
_PASSING_CAUSE = re.compile(
    rb": 5\d\d [A-Z]"
    rb"|TLS handshake timeout"
    rb"|i/o timeout"
    rb"|request canceled while waiting for connection"
    rb"|context deadline exceeded"
    rb"|connection reset by peer"
    rb"|: (?:unexpected )?EOF\b"
)

#: A cause that does not pass, on a pull-failure line or on any other: no such
#: image, no access, a rate limit (it lasts hours), a registry name nothing
#: resolves, a proxy that is not there. One of these anywhere in the output
#: means the step fails again however the registry answers, so it wins over a
#: passing failure of another image in the same run.
_LASTING_CAUSE = re.compile(
    rb"manifest unknown"
    rb"|pull access denied"
    rb"|(?<!permission )\bdenied: "
    rb"|\bunauthorized\b"
    rb"|toomanyrequests"
    rb"|no such host"
    rb"|proxyconnect tcp"
)

#: A lasting cause that is too common a phrase to read off any line: it counts
#: on a pull-failure line only.
_LASTING_ON_PULL_LINE = re.compile(rb"\bnot found\b|: 4\d\d [A-Z]")


def transient_pull_failure(output: bytes) -> str | None:
    """The line of *output* that shows a registry failing in passing, if that is all that failed.

    :param output: The captured output of a step that pulls images.
    :return: The first pull-failure line with a passing cause, or ``None``
        when there is none or the output also shows a failure that lasts.
    """
    passing: bytes | None = None
    for line in output.splitlines():
        if _LASTING_CAUSE.search(line):
            return None
        if not _PULL_FAILURE_LINE.search(line):
            continue
        if _LASTING_ON_PULL_LINE.search(line):
            return None
        if passing is None and _PASSING_CAUSE.search(line):
            passing = line
    return None if passing is None else passing.decode("utf-8", errors="replace").strip()


def _transient_failure_of(error: CapturedProcessError) -> str | None:
    """:func:`transient_pull_failure` of the output *error*'s step captured."""
    if isinstance(error, CapturedProcessTimeout) or error.spool_path is None:
        # A step stopped at its time limit was not failed by the registry, and
        # under --verbose the output went to the terminal, not to a file.
        return None
    try:
        return transient_pull_failure(error.spool_path.read_bytes())
    except OSError:
        return None


def run_pulling(
    cmd: Sequence[str],
    run: Callable[..., object],
    *,
    timeout: float | None = None,
    sleep: Callable[[float], None] = time.sleep,
    clock: Callable[[], float] = time.monotonic,
) -> None:
    """Run the image-pulling step *cmd* through *run*, again after a passing registry failure.

    *run* runs one argv, raising :class:`CapturedProcessError` when it fails
    (:func:`osprey.deployment.subprocess_capture.run_captured`). A step whose
    output shows a passing registry failure, and no other, runs again after
    each of :data:`PULL_RETRY_DELAYS_S`; the last attempt's failure is the one
    raised, as it happened. Any other failure is raised at once.

    *timeout* is the step's time limit, one for all its attempts together: a
    further attempt is handed what is left of it as ``timeout=``, and is not
    started with less than :data:`MIN_ATTEMPT_S` left. A further attempt
    stopped at what was left is reported against the whole limit.

    :param cmd: The ``compose up -d``, ``compose pull`` or image build argv,
        handed to *run* on every attempt.
    :param run: Runs one argv.
    :param timeout: Seconds all attempts may take together; ``None`` when the
        step has no time limit.
    :param sleep: Waits between attempts.
    :param clock: Reads a monotonic clock, in seconds.
    """
    deadline = None if timeout is None else clock() + timeout
    attempts = len(PULL_RETRY_DELAYS_S) + 1
    left = timeout
    for attempt, delay in enumerate((*PULL_RETRY_DELAYS_S, None), start=1):
        try:
            if left is None:
                run(list(cmd))
            else:
                run(list(cmd), timeout=left)
            return
        except CapturedProcessTimeout as stopped:
            if timeout is None or left == timeout:
                raise
            raise CapturedProcessTimeout(stopped.cmd, timeout, stopped.spool_path) from stopped
        except CapturedProcessError as error:
            failure = None if delay is None else _transient_failure_of(error)
            if failure is None or delay is None:
                raise
            if deadline is not None:
                left = deadline - clock() - delay
                if left < MIN_ATTEMPT_S:
                    raise
            logger.warning(
                "An image registry failed in passing (%s); trying again in %g s "
                "(attempt %d of %d). The failed attempt's output: %s",
                failure,
                delay,
                attempt + 1,
                attempts,
                error.spool_path,
            )
        sleep(delay)
