"""Shared helpers for testcontainers-backed tests.

Every testcontainers-backed suite in the tree takes its environment probes and
its start helpers from here, and each of them degrades to a skip rather than an
error when the host has no container engine. This module is the single home for
both.

Two start helpers live here because container suites split into two kinds, and
which one a suite wants is a real decision rather than a preference:
:func:`start_or_skip` for suites where an absent engine must not fail a
contributor's run, and :func:`start_or_fail` for suites that have already
established a daemon is present and for which a skip would be a vacuous green.
They sit side by side so that contrast is visible at the point of choosing.

The leading underscore keeps the module out of pytest collection: ``python_files``
matches ``test_*.py``/``*_test.py`` only, and a helper module that got collected
would report its imports as test failures.

Note on imports: ``docker`` is a ``dev``-extra dependency, so it is imported
lazily inside the functions that need it. A module-scope import would turn a
missing extra into a collection error for every test package that imports from
here. ``requests`` is a base dependency and is safe at module scope.
"""

import functools
import json
import logging
import shutil
import socket
import subprocess
import time
from collections.abc import Callable
from contextlib import suppress
from dataclasses import dataclass
from typing import Any, Literal, TypeVar

import pytest
import requests

logger = logging.getLogger(__name__)

ContainerT = TypeVar("ContainerT")


#: How long one Docker API call may take. docker-py's own 60 s fails reads that a
#: daemon behind parallel image builds answers minutes later, and the failure
#: reads as "Read timed out" or "Docker is not available".
DOCKER_API_TIMEOUT = 300


def lengthen_docker_api_timeout() -> None:
    """Give every docker-py client this process builds, testcontainers' included,
    :data:`DOCKER_API_TIMEOUT` in place of docker-py's 60 s.

    ``docker.from_env`` reads its default from its module at each call, and
    testcontainers builds its clients through it, so one assignment covers both.
    """
    try:
        import docker.client
    except ImportError:
        return
    docker.client.DEFAULT_TIMEOUT_SECONDS = DOCKER_API_TIMEOUT


def is_docker_available() -> bool:
    """Return True if the Docker daemon is reachable.

    Used to gate testcontainers-backed fixtures so that contributors
    without a running Docker engine see a skip rather than an error.
    """
    try:
        import docker

        client = docker.from_env(timeout=DOCKER_API_TIMEOUT)
        client.ping()
        return True
    except Exception as e:
        logger.warning(f"Docker not available: {e}")
        return False


#: How long ``docker info`` may take before the probe gives up. A healthy
#: daemon on a loaded host can take well over ten seconds to answer; the
#: figure is generous so that "slow" is reported as slow rather than as absent.
DOCKER_CLI_PROBE_TIMEOUT = 30.0


def docker_cli_unavailable_reason(*, timeout: float = DOCKER_CLI_PROBE_TIMEOUT) -> str | None:
    """Why the ``docker`` CLI cannot be used right now, or ``None`` when it can.

    For suites that shell out to ``docker build`` / ``docker run`` rather than
    going through the SDK, so the CLI itself has to be on ``PATH`` and the
    daemon behind it has to answer. The outcomes are worded apart because they
    call for different responses, and a skip reason is the only place a test
    report shows them: a probe that timed out names a loaded host (the suite
    would run — later), an unreachable daemon names an engine that is off, and
    a missing CLI names a machine that never had one. Collapsing the three into
    "docker not available" made a saturated developer box indistinguishable
    from one with no engine (#820).

    Args:
        timeout: Seconds to wait for ``docker info``.

    Returns:
        ``None`` when the CLI works; otherwise a one-line reason suitable for
        ``pytest.mark.skipif(..., reason=...)``.
    """
    if shutil.which("docker") is None:
        return "docker CLI not on PATH"
    try:
        probe = subprocess.run(["docker", "info"], capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return f"docker probe timed out after {timeout:g}s (daemon present but slow?)"
    except OSError as exc:
        return f"docker CLI could not be run: {exc}"
    if probe.returncode != 0:
        lines = (probe.stderr or probe.stdout).strip().splitlines()
        detail = lines[-1].strip() if lines else f"exit {probe.returncode}"
        return f"docker daemon not reachable: {detail}"
    return None


@functools.cache
def docker_cli_unavailable_reason_once() -> str | None:
    """:func:`docker_cli_unavailable_reason`, asked once per process.

    For the module-scope ``skipif`` guards: collection imports every one of
    them in every xdist worker, and each would otherwise run its own
    ``docker info`` for the same answer. A probe made at collection time
    describes the whole session, so the first answer stands for the rest.
    """
    return docker_cli_unavailable_reason()


class ContainerRuntimeNotAnswering(AssertionError):
    """The container runtime, not the test, is why a Docker-backed fixture failed.

    An ``AssertionError``, so it reports as the real failure it is: past a
    module's ``skipif`` the runtime is known to exist, and one that stops
    answering is a fact about the host that a skip would hide.
    """


def require_container_runtime(
    probe: Callable[[], object] | None = None,
    label: str = "the service",
    *,
    container: object | None = None,
    deadline: float = DOCKER_CLI_PROBE_TIMEOUT,
    service_timeout: float = 60.0,
) -> None:
    """The one readiness check every Docker-backed fixture passes before its first command.

    Waits up to *deadline* for the runtime to answer ``docker info``. Given a
    *probe* for a started service, it then waits for the service to accept a
    connection (:func:`wait_until_ready`, with *container* for its liveness
    and *service_timeout* as its quiet budget). A service that does not answer
    while the runtime has stopped answering too is reported as the runtime's
    failure, since the service's port is the runtime's forwarder.

    The fixture's own commands after this carry no budget of their own (see
    :func:`runtime_command`): a runtime that answered finishes a slow command,
    and the per-test timeout breaks a hang.

    Args:
        probe: Zero-argument callable that raises until the service answers;
            ``None`` when the fixture starts no service of its own yet.
        label: The service's name in a failure.
        container: The started container behind *probe*, when it is one.
        deadline: Seconds ``docker info`` may take before the runtime is the failure.
        service_timeout: Seconds the service may show no progress.

    Raises:
        ContainerRuntimeNotAnswering: The runtime did not answer within *deadline*.
        AssertionError: The runtime answers and the service never did.
    """
    reason = docker_cli_unavailable_reason(timeout=deadline)
    if reason is not None:
        raise ContainerRuntimeNotAnswering(_runtime_failure(reason))
    if probe is None:
        return
    try:
        wait_until_ready(probe, label, timeout=service_timeout, container=container)
    except AssertionError as exc:
        reason = docker_cli_unavailable_reason(timeout=deadline)
        if reason is None:
            raise
        raise ContainerRuntimeNotAnswering(
            f"{_runtime_failure(reason)}; {label} did not answer meanwhile"
        ) from exc


def _runtime_failure(reason: str) -> str:
    return f"the container runtime is the cause, not this test: {reason}"


def runtime_command(*args: str, **kwargs: Any) -> subprocess.CompletedProcess:
    """Run one ``docker`` CLI command of a fixture that passed :func:`require_container_runtime`.

    No ``timeout``: the readiness check is the bound on a runtime that does not
    answer, and a command on one that does ends on its own. A budget of the
    command's own failed a healthy test whenever a loaded runtime was slow.

    Args:
        *args: The command after ``docker``, e.g. ``"rm", "-f", name``.
        **kwargs: Passed to :func:`subprocess.run`.
    """
    if "timeout" in kwargs:
        raise TypeError("runtime_command takes no timeout; require_container_runtime bounds it")
    return subprocess.run(["docker", *args], **kwargs)


def is_image_present(reference: str) -> bool:
    """Return True if a local image matching ``reference`` exists.

    Distinguishes "this machine has no engine" from "this machine has an engine
    but was never asked to build the image", which are different situations that
    a plain start failure reports identically.

    Args:
        reference: Image reference, e.g. ``osprey-qmd:local-validate``.

    Returns:
        True when the local daemon can resolve the reference. False on an absent
        image, an unreachable daemon, or a missing ``docker`` package -- callers
        gate on :func:`is_docker_available` first, so those collapse together.
    """
    try:
        import docker

        docker.from_env().images.get(reference)
        return True
    except Exception as e:
        logger.warning(f"Image {reference} not present: {e}")
        return False


#: How long one whole ``docker pull`` may take, wall clock. A test bound, not a
#: served value: it covers fetching a small image on a loaded host and sits
#: under the harness hang-breaker, so a slow pull fails as a pull.
IMAGE_PULL_BUDGET = 300.0


def ensure_image(reference: str, *, budget: float = IMAGE_PULL_BUDGET) -> None:
    """Make ``reference`` present locally, pulling it once if it is absent.

    For suites that ``docker run`` an image under a short per-run bound: the
    pull happens here, under its own budget, so a slow pull is reported as a
    pull and never as a timeout of the first run that happened to need it.
    The pull goes through the CLI under a subprocess timeout, which bounds the
    whole pull rather than each socket read.

    Args:
        reference: Image reference, e.g. ``nginx:1.31.10-alpine``.
        budget: Seconds the whole ``docker pull`` may take.

    Raises:
        AssertionError: The pull timed out, could not be started, or exited
            non-zero. The message names the reference, the elapsed time and
            either the budget or the pull's last output line.
    """
    if is_image_present(reference):
        return
    started = time.monotonic()
    try:
        pull = subprocess.run(
            ["docker", "pull", reference], capture_output=True, text=True, timeout=budget
        )
    except subprocess.TimeoutExpired:
        detail = f"no answer within the {budget:g}s pull budget"
    except OSError as exc:
        detail = f"docker CLI could not be run: {exc}"
    else:
        if pull.returncode == 0:
            return
        lines = (pull.stderr or pull.stdout).strip().splitlines()
        detail = lines[-1].strip() if lines else f"exit {pull.returncode}"
    elapsed = time.monotonic() - started
    raise AssertionError(f"pulling {reference} failed after {elapsed:.1f}s: {detail}")


def stop_quietly(container: object) -> None:
    """Stop a container, swallowing teardown errors.

    ``stop()`` calls ``remove(force=True)``, which raises ``NotFound`` when the
    container is already gone — the same case testcontainers' own reaper
    suppresses. Letting that escape turns a clean run into an ERROR at teardown.

    Used both to discard a container built by a failed start attempt and as the
    teardown for fixtures that own one.
    """
    with suppress(Exception):
        container.stop()  # type: ignore[attr-defined]


def start_or_skip(
    factory: Callable[[], ContainerT],
    label: str,
    *,
    backoff: float = 3.0,
) -> ContainerT:
    """Start a container built by ``factory``, skipping the test on failure.

    ``factory`` must *build and return a new container object* on every call.
    A retry always builds a fresh one: ``DockerContainer.start()`` assigns
    ``self._container`` before the readiness wait, so reusing the object after a
    timeout would orphan the container started by the first attempt.

    The ``except`` chain is ordered, and the order is load-bearing because
    ``ImageNotFound ⊂ NotFound ⊂ APIError ⊂ RequestException``:

    * ``docker.errors.NotFound`` — a missing image or resource. Not transient,
      so skip immediately; a second 120s readiness wait cannot help.
    * ``requests.exceptions.RequestException`` or the BUILTIN ``ConnectionError``
      — a flaky daemon or registry call, or testcontainers' own port-publish
      race. Retried once after ``backoff`` seconds.
    * ``Exception`` — anything else, notably ``TimeoutError``. Skip immediately.

    The builtin ``ConnectionError`` is named explicitly because it is NOT one of
    the requests errors, however much it looks like one:
    ``requests.exceptions.ConnectionError`` is a ``RequestException`` and is
    caught by that arm, while the builtin sits on the other branch of
    ``OSError`` and is not. Testcontainers raises the builtin one directly when
    a container's port mapping is not published yet
    (``docker_client.py``, "Port mapping for container ... is not available"),
    which is the ryuk reaper racing its own port publish — testcontainers itself
    classes it transient (``waiting_utils.TRANSIENT_EXCEPTIONS``). Without this,
    that race fell through to the final ``except Exception`` and skipped on the
    spot, turning a whole container module into an all-skipped run that a reader
    cannot tell apart from a host with no Docker. A silent green on the only
    real-server coverage a route has is worse than a red one.

    A host with no Docker engine at all is untouched by this and still skips on
    the first attempt: ``docker.from_env()`` raises ``DockerException``, which is
    neither a ``RequestException`` nor a ``ConnectionError`` and lands in the
    final arm.

    ``backoff`` is keyword-only so tests can pass ``backoff=0`` instead of
    paying real wall clock for the retry sleep.

    Args:
        factory: Zero-argument callable returning a fresh, unstarted container.
        label: Human-readable name for the container, used in skip messages.
        backoff: Seconds to wait before the single retry.

    Returns:
        The started container.

    Raises:
        Skipped: Via ``pytest.skip`` when the container cannot be started.
    """
    import docker.errors

    max_attempts = 2
    for attempt in range(1, max_attempts + 1):
        container = factory()
        try:
            container.start()  # type: ignore[attr-defined]
            return container
        except docker.errors.NotFound as exc:
            stop_quietly(container)
            pytest.skip(_skip_message(label, exc, attempt))
        except (requests.exceptions.RequestException, ConnectionError) as exc:
            stop_quietly(container)
            if attempt == max_attempts:
                pytest.skip(_skip_message(label, exc, attempt))
            logger.warning(
                f"{label}: start attempt {attempt} failed "
                f"({type(exc).__name__}: {exc}); retrying in {backoff}s"
            )
            time.sleep(backoff)
        except Exception as exc:
            stop_quietly(container)
            pytest.skip(_skip_message(label, exc, attempt))

    raise AssertionError("unreachable: retry loop always skips or returns")


#: Attempts a container start gets before a fail-hard lane gives up. The failure
#: this absorbs is a testcontainers race, not a slow image: it reads the
#: published port mapping the instant the container starts and raises when
#: Docker has not published it yet. Builtin ``ConnectionError`` is an
#: ``OSError``, so a helper that skips on any exception would turn that race
#: into a vacuous green.
CONTAINER_START_ATTEMPTS = 4

#: Seconds between the attempts of :func:`start_or_fail`.
CONTAINER_START_BACKOFF_S = 2.0


def start_or_fail(
    factory: Callable[[], ContainerT],
    label: str,
    port: int,
    *,
    backoff: float = CONTAINER_START_BACKOFF_S,
) -> tuple[ContainerT, int]:
    """Start a container built by ``factory`` and read its published port.

    The fail-hard counterpart to :func:`start_or_skip`, for lanes that have
    already established a daemon is present. Two things make ``start_or_skip``
    wrong for such a lane, and dangerously so:

    1. Docker availability is checked before this is called, so past this point
       a container that will not start is a defect in the image, the corpus or
       the host, not an absent optional dependency — and a lane whose whole job
       is to prove a container-backed feature works must not be able to report
       success having executed nothing.
    2. The commonest failure is transient and ``start_or_skip`` does not retry
       it. testcontainers raises a **builtin** ``ConnectionError`` ("Port mapping
       for container ... is not available"). Builtin ``ConnectionError`` is an
       ``OSError``, not a ``requests.exceptions.RequestException``, so it lands
       in that helper's bare ``except Exception`` and skips on the first attempt.
       Observed on a second consecutive run: ``12 skipped ... exit 0``.

    **Reading the published port is part of the retried operation, not a step
    after it.** testcontainers queries the mapping the instant the container
    starts, so the same race bites twice. Retrying only ``start()`` leaves the
    second one live and it surfaces as a container that started fine and a test
    that died reading its port — observed as ``23 errors`` in a run whose
    containers were all healthy. Retrying inside the loop also means a failed
    attempt is discarded and a *fresh* container is built, rather than the port
    being re-read from the same one that never published it.

    Args:
        factory: Zero-argument callable returning a fresh, unstarted container.
            Called again per attempt — ``start()`` assigns the container handle
            before its readiness wait, so reusing the object would orphan the
            container a failed attempt started.
        label: Human-readable name for the container, used in the failure.
        port: Container port whose host mapping to resolve.
        backoff: Seconds between attempts.

    Returns:
        Tuple of the started container and its published host port.

    Raises:
        AssertionError: If every attempt failed.
    """
    failures: list[str] = []
    for attempt in range(1, CONTAINER_START_ATTEMPTS + 1):
        container = factory()
        try:
            container.start()  # type: ignore[attr-defined]
            return container, int(container.get_exposed_port(port))  # type: ignore[attr-defined]
        except Exception as exc:  # every start failure is retried alike
            stop_quietly(container)
            failures.append(f"attempt {attempt}: {type(exc).__name__}: {exc}")
            logger.warning("%s: start attempt %d failed (%s)", label, attempt, exc)
            if attempt < CONTAINER_START_ATTEMPTS:
                time.sleep(backoff)

    remedy = ""
    if any("testcontainers-ryuk" in failure for failure in failures):
        # The first failure is the cause and the 409s are cascade: testcontainers
        # left a half-started reaper behind and every retry collides with its
        # name. Surfaced here because the cascade buries the real first line and
        # reads like a defect in the image. See tests/README.md §6 "Containers".
        remedy = (
            "\n\nThe 409 'container name testcontainers-ryuk-... already in use' lines are "
            "CASCADE, not the cause — read the first failure above. testcontainers' own "
            "reaper races Docker Desktop's port forwarder on macOS. Remove the stale "
            "reaper (`docker rm -f <its id>`) and re-run with "
            "TESTCONTAINERS_RYUK_DISABLED=1, which tests/README.md recommends for local "
            "macOS runs only — every fixture here stops its own containers. Do NOT set it "
            "in CI; Linux daemons do not show the race."
        )
    raise AssertionError(
        f"{label}: container would not start in {CONTAINER_START_ATTEMPTS} attempts, and the "
        f"docker daemon is reachable — this is a real failure, not a missing dependency.\n"
        + "\n".join(failures)
        + remedy
    )


#: Hard ceiling on a readiness wait, whatever progress the subject is making.
#: A progress-extended wait is only safe with a ceiling above it: a subject that
#: logs continuously and never answers would otherwise hold the run open for as
#: long as it stayed chatty, trading one stall for another.
READINESS_CEILING = 300.0

#: Log lines read per round to tell "still booting" from "sitting there quiet".
#: A tail rather than the whole log because this is read every *interval*
#: seconds and a boot log runs to thousands of lines.
_PROGRESS_TAIL_LINES = 3

#: Log lines a readiness failure quotes from the container it waited on: enough
#: to show the error a boot died on or the step it sat in.
_FAILURE_TAIL_LINES = 20

#: Container states from which the subject can no longer become ready. Reaching
#: one is terminal: the remaining budget cannot help, and spending it anyway
#: reports a dead container in the words of a slow one.
_TERMINAL_STATES = frozenset({"exited", "dead", "removing"})

#: How a readiness wait that ended on a terminal state opens its ``ending``. One
#: spelling, because three readers key on it: the failure text, the exit detail
#: appended to it, and the error type the wait raises.
_EXITED_ENDING_PREFIX = "the container reached state"


#: Seconds one daemon call of a state read may take. A readiness wait reads
#: liveness every round, and a failure reads the state of a store that stopped
#: answering; both run at moments the daemon is often slow too, so each call is
#: bounded rather than left to the client's default minute.
CONTAINER_STATE_TIMEOUT = 10.0


class _BoundedDaemon:
    """A docker client of its own whose every call is bounded by *timeout*.

    Opened at the first lookup, so a caller that never reads a container never
    asks the daemon anything, and closed by :meth:`close`, which is safe to call
    whether or not it was opened.
    """

    def __init__(self, timeout: float) -> None:
        self._timeout = timeout
        self._client: Any = None

    def get(self, container_id: str) -> Any:
        """The daemon's current view of the container with *container_id*.

        Raises:
            Exception: Whatever the client raises when the daemon does not
                answer within the timeout or no longer knows the container.
        """
        if self._client is None:
            import docker

            self._client = docker.from_env(timeout=self._timeout)
        return self._client.containers.get(container_id)

    def close(self) -> None:
        """Close the client if it was opened."""
        if self._client is not None:
            self._client.close()
            self._client = None


class ContainerExitedError(AssertionError):
    """A readiness wait ended because the container it was waiting on exited.

    An ``AssertionError``, so a caller that does nothing special reports it as
    the real failure it is. It is its own type because it is the one ending a
    caller can do something about: a container that is still running and will
    not answer is the same container on a second look, while one that exited
    during its own boot is gone, and only a fresh one can come up differently.
    """


class PublishedPortContradiction(AssertionError):
    """What answers on the subject's published port contradicts the subject itself.

    A probe raises it when the host side of the port says something the subject
    cannot be saying: the subject logged that it serves, and the port still
    refuses after the forwarder has had time to bind, or another process
    answers in its place. Waiting longer reads the same port again, so a
    readiness wait ends on it at once. An ``AssertionError``, so a caller that
    does nothing special reports it as the real failure it is.
    """


class ForeignListenerError(PublishedPortContradiction):
    """Something other than the subject answered on the subject's published port.

    A probe raises it when the reply is not the subject's protocol at all. On a
    host where the container runtime forwards a port it chose inside its VM, a
    process on the host can already hold that port on the loopback address, and
    the host routes the probe to it rather than to the forwarder. The subject
    may be up and healthy, but nothing reaches it on that port, so waiting
    cannot help; like an exited container, only a fresh one, published on
    another port, can come up differently.
    """


#: How a readiness wait that a foreign listener ended opens its ``ending``.
_FOREIGN_ENDING = "a foreign listener answered on the published port"

#: How a readiness wait that any other published-port contradiction ended
#: opens its ``ending``.
_CONTRADICTION_ENDING = "the published port contradicted the subject's own ready signal"


#: Bytes of a reply :func:`probe_published_port` reads: enough for an HTTP
#: status line, or to quote whatever else answered.
_PORT_ANSWER_HEAD_BYTES = 64


@dataclass(frozen=True)
class PortAnswer:
    """What answered one connection to a published port.

    Attributes:
        kind: ``"refused"`` when nothing took the connection, or something took
            it and closed it without a byte; ``"http"`` when the reply opens
            with an HTTP status line; ``"foreign"`` for any other reply.
        status: The HTTP status code of an ``"http"`` answer, else ``None``.
        head: The first bytes of the reply, empty for ``"refused"``.
    """

    kind: Literal["refused", "foreign", "http"]
    status: int | None = None
    head: bytes = b""


def probe_published_port(
    port: int, *, host: str = "127.0.0.1", path: str = "/health", timeout: float
) -> PortAnswer:
    """Say what answers on *host*:*port*: nothing, an HTTP server, or something else.

    One raw connection, one ``GET`` and the reply's first line, so the answer
    does not depend on any client library's reading of a reply that is not its
    protocol. A reset or a close with no byte reads as refused, the same
    reading :func:`_is_refused_connection` gives a wrapped client error: a
    forwarder whose far side is not listening accepts and drops at once. A
    listener that writes a few bytes and holds the connection open is read by
    the bytes it wrote.

    Args:
        port: The published port on *host*.
        host: The address the port is published on.
        path: The request path sent, so an HTTP server answers a real request.
        timeout: Seconds the connection and the read may each take.

    Raises:
        OSError: When the connection or the read neither succeeds nor is
            refused within *timeout*, and no byte of a reply arrived.
    """
    head = b""
    try:
        with socket.create_connection((host, port), timeout=timeout) as sock:
            sock.sendall(f"GET {path} HTTP/1.0\r\nHost: {host}\r\n\r\n".encode("ascii"))
            while len(head) < _PORT_ANSWER_HEAD_BYTES and b"\n" not in head:
                chunk = sock.recv(_PORT_ANSWER_HEAD_BYTES - len(head))
                if not chunk:
                    break
                head += chunk
    except (ConnectionRefusedError, ConnectionResetError):
        # A reset after the reply began still leaves the bytes that answered.
        if not head:
            return PortAnswer(kind="refused")
    except TimeoutError:
        # A listener that wrote and then held the connection is read by what it wrote.
        if not head:
            raise
    if not head:
        return PortAnswer(kind="refused")
    if head.startswith(b"HTTP/"):
        fields = head.split(maxsplit=2)
        status = int(fields[1]) if len(fields) > 1 and fields[1].isdigit() else None
        return PortAnswer(kind="http", status=status, head=head)
    return PortAnswer(kind="foreign", head=head)


#: Seconds a published port may go on refusing after the subject logged that
#: it serves. The ready line is written inside the container; the host side of
#: the port is bound by a forwarder the runtime starts on its own schedule, so
#: for a short while after the line a refusal is that forwarder still binding,
#: not a contradiction.
PUBLISHED_PORT_SETTLE_S = 10.0


def published_port_contradiction(
    answer: PortAnswer, *, host: str, port: int, ready_for: float | None
) -> PublishedPortContradiction | None:
    """The contradiction *answer* states about a subject, or ``None`` when it states none.

    A foreign answer always contradicts: whatever replied is not the subject.
    A refusal contradicts only once the subject has logged ready and the
    refusal has outlasted :data:`PUBLISHED_PORT_SETTLE_S`; before that it is
    the port not being bound yet. An HTTP answer is the subject's to judge.

    Args:
        answer: What :func:`probe_published_port` read on the port.
        host: The address the port is published on, for the message.
        port: The published port, for the message.
        ready_for: Seconds since the first probe that saw the subject's ready
            line, or ``None`` when no probe has seen it yet.
    """
    if answer.kind == "foreign":
        return ForeignListenerError(
            f"{host}:{port} answered {answer.head!r}, which is not an HTTP reply"
        )
    if answer.kind == "refused" and ready_for is not None and ready_for >= PUBLISHED_PORT_SETTLE_S:
        return PublishedPortContradiction(
            f"started and logged ready, but the published port {host}:{port} still refused "
            f"connections {ready_for:.1f}s after a probe first saw the ready line"
        )
    return None


class PublishedPortWatch:
    """A subject's published port, read against the subject's own ready line.

    Each :meth:`contradiction` probes the port once and says whether the answer
    contradicts the subject. The settle window a refusal is allowed runs from
    the first call that reported the ready line logged.

    Args:
        port: The published port on *host*.
        host: The address the port is published on.
        path: The request path the probe sends.
        timeout: Seconds one probe's connection and read may each take.
        clock: Monotonic seconds; ``time.monotonic`` when omitted.
    """

    def __init__(
        self,
        port: int,
        *,
        host: str = "127.0.0.1",
        path: str = "/health",
        timeout: float,
        clock: Callable[[], float] | None = None,
    ) -> None:
        self.port = port
        self.host = host
        self.path = path
        self.timeout = timeout
        self._clock = clock if clock is not None else time.monotonic
        self._ready_seen_at: float | None = None

    def contradiction(self, *, logged_ready: bool) -> PublishedPortContradiction | None:
        """Probe the port once and return the contradiction it states, if any.

        Args:
            logged_ready: Whether the subject's log holds its ready line now.

        Raises:
            OSError: When the probe neither connects nor is refused in time.
        """
        answer = probe_published_port(
            self.port, host=self.host, path=self.path, timeout=self.timeout
        )
        now = self._clock()
        if logged_ready and self._ready_seen_at is None:
            self._ready_seen_at = now
        ready_for = None if self._ready_seen_at is None else now - self._ready_seen_at
        return published_port_contradiction(
            answer, host=self.host, port=self.port, ready_for=ready_for
        )


class RuntimeContainer:
    """A container known only by name, read through its runtime's CLI.

    The handle :func:`wait_until_ready` takes for a container that ``docker
    compose`` or the runtime CLI started rather than testcontainers: it offers
    the same surface (``get_wrapped_container()``, ``reload()``, ``status``,
    ``attrs``, ``logs(tail=)``), so the wait reads it like any other. It goes
    through the CLI rather than an SDK socket, so it reads a docker and a
    podman container alike.

    Every read raises when the runtime cannot answer — an unknown name, a
    failed command, a timeout — which the wait treats as "unreadable, keep
    waiting", never as a dead container.

    Args:
        name: The container's name as the runtime knows it.
        runtime: The runtime CLI to call, ``docker`` or ``podman``.
    """

    def __init__(self, name: str, runtime: str = "docker") -> None:
        self.name = name
        self.runtime = runtime
        self.attrs: dict = {}
        self.status: str | None = None

    def get_wrapped_container(self) -> "RuntimeContainer":
        return self

    def reload(self) -> None:
        """Read the container's state from ``<runtime> inspect``."""
        result = self._run("inspect", self.name)
        attrs = json.loads(result.stdout)[0]
        self.status = str(attrs["State"]["Status"])
        self.attrs = attrs

    def logs(self, tail: int | None = None) -> bytes:
        """What the container wrote, stdout and stderr as the one stream it wrote.

        The two streams come back interleaved in the order they were written, so
        the log only ever grows at its end and a byte offset into an earlier read
        still marks the same point in a later one.

        Args:
            tail: Lines to return from the end, or ``None`` for the whole log.
        """
        tail_args = () if tail is None else ("--tail", str(tail))
        return self._run("logs", *tail_args, self.name, merge_streams=True).stdout

    def _run(self, *args: str, merge_streams: bool = False) -> subprocess.CompletedProcess:
        result = subprocess.run(
            [self.runtime, *args],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT if merge_streams else subprocess.PIPE,
            timeout=CONTAINER_STATE_TIMEOUT,
        )
        if result.returncode != 0:
            output = result.stdout if merge_streams else result.stderr
            detail = output.decode("utf-8", "replace").strip()
            raise RuntimeError(f"{self.runtime} {args[0]} {self.name}: {detail}")
        return result


def wait_until_ready(
    probe: Callable[[], object],
    label: str,
    *,
    timeout: float = 60.0,
    interval: float = 0.5,
    container: object | None = None,
    ceiling: float = READINESS_CEILING,
) -> None:
    """Call *probe* until it stops raising, or fail once the subject stalls.

    A started container is not yet a reachable one. testcontainers' own
    readiness check runs *inside* the container, so it reports ready while the
    host side of the published port is still being wired up; the first
    connection from the host is then refused or reset. Waiting for the store to
    answer a request the test itself makes is the signal the code exposes, and
    it replaces sleeping for however long the forwarder happened to take on the
    machine the number was measured on.

    Fail-hard for the reason :func:`start_or_fail` gives: past a successful
    ``start()`` the daemon is present, so a port that never answers is a defect
    and a skip here would be a vacuous green.

    **Pass *container* whenever the subject is one.** Without it the only signal
    is the probe's raise-or-return, which cannot tell a subject still working
    its way up from one that will never answer: both spend the whole budget and
    are then reported in the same words. The difference is material for an image
    whose entrypoint boots in more than one phase, because the ready signal a
    container library reports can belong to a throwaway first phase — leaving
    this wait to cover a startup that has not begun, on a budget measured as if
    it had. Given the container, each round also reads its state, and the wait

    * gives up **at once** once it has exited, quoting the exit code and the
      tail of its log, instead of spending the budget and then blaming the host;
    * treats a log that is still growing as work in progress and restarts
      *timeout* from that moment, making *timeout* the length of silence the
      subject is allowed rather than the length of its whole boot;
    * quotes the tail of its log in the failure however the wait ended, since
      a container that is still running and will not answer says why there too.

    That last part is what a fixed window cannot get right, because how long a
    boot takes is a property of the machine rather than of the subject: an image
    that comes up in seconds on an idle laptop takes far longer on a box already
    running two test suites and a container engine, and a window sized on the
    first is a flake on the second. *ceiling* bounds the wait regardless.

    Probe failures are classified for the *message* only, never to cut the wait
    short. A refused connection means nothing is listening yet; any other
    failure means something answered and would not serve the request. Both are
    worth telling apart in a report and neither is safe to act on, since a
    server part-way through its own initialisation legitimately rejects a
    request it will accept a moment later.

    Args:
        probe: Zero-argument callable that raises while the subject is not
            ready and returns anything at all once it is. Keep it short —
            it is called repeatedly, so a client built inside it wants a
            selection or connect timeout well under *interval*.
        label: Human-readable name for the subject, used in the failure.
        timeout: Seconds the subject may show no progress before the wait gives
            up. Without *container* there is no progress to see and this is a
            plain deadline.
        interval: Seconds between attempts.
        container: The started container being waited on, when the subject is
            one. Supplies the liveness and progress signals above; omitted, the
            wait is a fixed window.
        ceiling: Seconds the whole wait may take, however much progress there is.

    Raises:
        ContainerExitedError: If the wait ended because *container* reached a
            terminal state. A subclass of ``AssertionError``.
        PublishedPortContradiction: At once, re-raised as the probe's own type
            with the wait's account, when *probe* raises one: another process
            answers on the port (:class:`ForeignListenerError`), or the port
            refuses a subject that logged ready.
        AssertionError: If no call succeeded before the wait ended for any
            other reason.
    """
    started = time.monotonic()
    hard_deadline = started + ceiling
    deadline = started + timeout
    last: BaseException | None = None
    attempts = 0
    only_refusals = True
    seen_tail: bytes | None = None
    ending = ""

    # One bounded client serves every liveness read of this wait.
    daemon = _BoundedDaemon(CONTAINER_STATE_TIMEOUT)
    try:
        while True:
            attempts += 1
            try:
                probe()
            except PublishedPortContradiction as exc:
                last = exc
                ending = (
                    _FOREIGN_ENDING
                    if isinstance(exc, ForeignListenerError)
                    else _CONTRADICTION_ENDING
                )
                break
            except Exception as exc:  # any other failure means "not ready yet"
                last = exc
                only_refusals = only_refusals and _is_refused_connection(exc)
            else:
                return

            if container is not None:
                status, tail = _container_liveness(container, daemon)
                if status in _TERMINAL_STATES:
                    ending = f"{_EXITED_ENDING_PREFIX} {status!r}"
                    break
                if tail is not None and tail != seen_tail:
                    if seen_tail is not None:
                        deadline = time.monotonic() + timeout
                    seen_tail = tail

            now = time.monotonic()
            if now >= hard_deadline:
                ending = f"it reached the {ceiling:g}s ceiling"
                break
            if now >= deadline:
                ending = f"it went {timeout:g}s without visible progress"
                break
            time.sleep(interval)

        if ending.startswith(_EXITED_ENDING_PREFIX):
            failure: type[AssertionError] = ContainerExitedError
        elif isinstance(last, PublishedPortContradiction):
            failure = type(last)
        else:
            failure = AssertionError
        raise failure(
            _readiness_failure(
                label=label,
                elapsed=time.monotonic() - started,
                attempts=attempts,
                ending=ending,
                only_refusals=only_refusals,
                last=last,
                container=container,
            )
        )
    finally:
        daemon.close()


def _is_refused_connection(exc: BaseException) -> bool:
    """Whether *exc* says nothing was listening, as opposed to answering badly.

    Walks the ``__cause__``/``__context__`` chain because the client libraries
    these probes use wrap the socket error: pymongo reports a refused port as a
    ``ServerSelectionTimeoutError`` whose text carries the refusal, so the type
    alone decides nothing. The rendered text is consulted for the same reason.
    """
    seen: set[int] = set()
    current: BaseException | None = exc
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if isinstance(current, ConnectionRefusedError | ConnectionResetError):
            return True
        current = current.__cause__ or current.__context__
    text = str(exc).lower()
    return "connection refused" in text or "connection reset" in text


def _container_liveness(
    container: object, daemon: _BoundedDaemon
) -> tuple[str | None, bytes | None]:
    """Read *container*'s state and the tail of its log.

    A docker container, one whose wrapped container has an ``id``, is read
    through *daemon*: two daemon calls, each bounded by *daemon*'s timeout, the
    lookup that returns the current state and the log tail. Any other subject,
    a child process seen through the same interface, reads its own state.

    Returns ``(None, None)`` when the daemon will not answer. A readiness wait
    that could not read the state must keep waiting on the probe alone rather
    than treat an unreadable container as a dead one — a daemon too busy to
    answer is exactly the condition this wait exists to sit through.
    """
    try:
        wrapped = container.get_wrapped_container()  # type: ignore[attr-defined]
        container_id = getattr(wrapped, "id", None)
        if container_id is None:
            wrapped.reload()
        else:
            wrapped = daemon.get(container_id)
        status = str(wrapped.status)
        tail = wrapped.logs(tail=_PROGRESS_TAIL_LINES)
    except Exception as exc:  # an unreadable container is not a verdict
        logger.debug("could not read container state: %s", exc)
        return None, None
    return status, tail if isinstance(tail, bytes) else b""


def _container_exit_detail(container: object) -> str:
    """The exit code and last log lines of a container that stopped, if readable."""
    try:
        wrapped = container.get_wrapped_container()  # type: ignore[attr-defined]
        state = wrapped.attrs.get("State", {})
        code = state.get("ExitCode")
        error = str(state.get("Error") or "").strip()
    except Exception as exc:  # diagnosis is best-effort
        logger.debug("could not read container exit detail: %s", exc)
        return ""
    detail = f"\nexit code: {code}"
    if error:
        detail += f" ({error})"
    return detail + _container_log_tail(container)


def _container_log_tail(container: object) -> str:
    """The last log lines of *container* as a failure paragraph, if readable."""
    try:
        wrapped = container.get_wrapped_container()  # type: ignore[attr-defined]
        tail = wrapped.logs(tail=_FAILURE_TAIL_LINES).decode("utf-8", "replace").strip()
    except Exception as exc:  # diagnosis is best-effort
        logger.debug("could not read container log tail: %s", exc)
        return ""
    return f"\nlast log lines:\n{tail}" if tail else ""


def _readiness_failure(
    *,
    label: str,
    elapsed: float,
    attempts: int,
    ending: str,
    only_refusals: bool,
    last: BaseException | None,
    container: object | None,
) -> str:
    """Compose the failure for a readiness wait that ran out.

    Says which of the two shapes the run had, because they send a reader to
    different places: a port that never opened is the subject or its image,
    while a subject that answered and kept refusing is the request the probe
    makes — most often its credentials.
    """
    if ending == _FOREIGN_ENDING:
        message = (
            f"{label}: started, but never reached — {ending} after {elapsed:.1f}s "
            f"and {attempts} attempt(s): its reply is not the subject's protocol, so "
            f"another process on this host holds the port the runtime published."
        )
    elif ending == _CONTRADICTION_ENDING:
        message = (
            f"{label}: started, but never reached — {ending} after {elapsed:.1f}s "
            f"and {attempts} attempt(s): the port the runtime published does not "
            f"answer for the subject that logged it serves."
        )
    else:
        if only_refusals:
            shape = "nothing ever listened on the port"
        else:
            shape = "something answered but would not serve the probe"
        message = (
            f"{label}: started, but never answered — {ending} after {elapsed:.1f}s "
            f"and {attempts} attempt(s), and {shape}. The daemon is reachable, so this "
            f"is a real failure, not a missing dependency."
        )
    if container is not None and ending.startswith(_EXITED_ENDING_PREFIX):
        message += _container_exit_detail(container)
    elif container is not None:
        message += _container_log_tail(container)
    return f"{message}\nlast attempt: {type(last).__name__}: {last}"


def _skip_message(label: str, exc: BaseException, attempt: int) -> str:
    """Build a skip message naming the container, attempt count, and cause.

    The exception type *is* the diagnosis, so it is reported verbatim rather
    than mapped onto a bucket taxonomy.
    """
    return (
        f"{label}: container failed to start after {attempt} attempt(s) — "
        f"{type(exc).__name__}: {exc}"
    )


#: States that end a container's run, for which the exit code is the fact.
_STOPPED_STATES = frozenset({"exited", "dead"})


def container_state(container: object, *, timeout: float = CONTAINER_STATE_TIMEOUT) -> str:
    """Say in one line what state a started container is in right now.

    ``running`` or ``paused`` for a live container, ``exited (code N)`` or
    ``dead (code N)`` for one that stopped, with ``, out of memory`` added when
    the kernel killed it for memory, and ``gone`` when the daemon no longer
    knows it. It is read from the daemon on a client of its own, so a slow
    daemon costs *timeout* seconds at most.

    Never raises: it is called while another failure is being reported, and
    that failure is the one to report. A state it cannot read comes back as
    ``unreadable (<error>)``, which is itself a fact about the daemon.

    Args:
        container: The started testcontainers container.
        timeout: Seconds the daemon may take to answer.

    Returns:
        The state line.
    """
    try:
        import docker
        import docker.errors
    except ImportError as exc:
        return f"unreadable ({type(exc).__name__}: {exc})"
    daemon = _BoundedDaemon(timeout)
    try:
        container_id = container.get_wrapped_container().id  # type: ignore[attr-defined]
        state = daemon.get(container_id).attrs.get("State") or {}
    except docker.errors.NotFound:
        return "gone"
    except Exception as exc:
        # Reported as the state, never raised over the failure being reported.
        return f"unreadable ({type(exc).__name__}: {exc})"
    finally:
        daemon.close()
    status = str(state.get("Status") or "unknown")
    if status not in _STOPPED_STATES:
        return status
    line = f"{status} (code {state.get('ExitCode')}"
    if state.get("OOMKilled"):
        line += ", out of memory"
    return line + ")"
