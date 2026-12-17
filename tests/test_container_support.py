"""Unit tests for the shared testcontainers helpers.

These drive ``start_or_skip`` with fake factories — no Docker engine, no
containers, no network — so they run in the plain unit lane.

Every skip case is asserted inside ``pytest.raises(pytest.skip.Exception)``.
A test that merely *calls* code raising ``Skipped`` reports SKIPPED with exit 0
and executes none of its assertions: it looks green while proving nothing.
"""

import socket
import subprocess
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread
from types import SimpleNamespace

import pytest
import requests

from tests import _container_support
from tests._container_support import (
    CONTAINER_STATE_TIMEOUT,
    DOCKER_CLI_PROBE_TIMEOUT,
    PUBLISHED_PORT_SETTLE_S,
    ContainerExitedError,
    ContainerRuntimeNotAnswering,
    ForeignListenerError,
    PortAnswer,
    PublishedPortContradiction,
    PublishedPortWatch,
    RuntimeContainer,
    container_state,
    docker_cli_unavailable_reason,
    ensure_image,
    probe_published_port,
    published_port_contradiction,
    require_container_runtime,
    runtime_command,
    start_or_skip,
    wait_until_ready,
)
from tests._scoped_stdlib import scoped

# ``docker`` is a ``dev``-extra dependency. Importing it at module scope would
# make this file ERROR at collection wherever the extra is absent — the very
# outcome ``_container_support`` keeps its own ``docker`` import lazy to avoid.
# ``importorskip`` degrades to a clean skip instead. The real exception class is
# used deliberately rather than a stand-in: the ordered ``except`` chain is only
# meaningful against the genuine ``ImageNotFound ⊂ NotFound ⊂ APIError ⊂
# RequestException`` hierarchy, which a fake could not reproduce.
docker_errors = pytest.importorskip("docker.errors")


class FakeContainer:
    """Minimal stand-in for a testcontainers container object.

    ``start`` raises the next error queued for it, or succeeds. ``stop`` records
    the call so tests can assert that failed attempts are cleaned up.
    """

    def __init__(self, error: BaseException | None):
        self.error = error
        self.started = False
        self.stop_calls = 0

    def start(self):
        self.started = True
        if self.error is not None:
            raise self.error
        return self

    def stop(self):
        self.stop_calls += 1


class RecordingFactory:
    """Zero-arg factory yielding a fresh ``FakeContainer`` per call.

    Mirrors the contract ``start_or_skip`` relies on: a retry must build a new
    container rather than restart the previous object.
    """

    def __init__(self, *errors: BaseException | None):
        self.errors = list(errors)
        self.containers: list[FakeContainer] = []

    def __call__(self) -> FakeContainer:
        error = self.errors[len(self.containers)]
        container = FakeContainer(error)
        self.containers.append(container)
        return container

    @property
    def call_count(self) -> int:
        return len(self.containers)

    @property
    def stop_calls(self) -> int:
        return sum(c.stop_calls for c in self.containers)


def test_retryable_failure_twice_skips_after_two_attempts():
    """Two consecutive transport errors exhaust the single retry and skip."""
    exc = requests.exceptions.RequestException("connection reset by peer")
    factory = RecordingFactory(exc, requests.exceptions.RequestException("still down"))

    with pytest.raises(pytest.skip.Exception) as ei:
        start_or_skip(factory, label="flaky-db", backoff=0)

    assert "flaky-db" in ei.value.msg
    assert "RequestException" in ei.value.msg
    assert "still down" in ei.value.msg
    assert factory.call_count == 2
    assert factory.stop_calls == 2
    # A retry must not restart the first object — each attempt gets its own.
    assert factory.containers[0] is not factory.containers[1]


def test_retryable_failure_then_success_returns_second_container():
    """The retry returns the freshly built container, not the failed one."""
    factory = RecordingFactory(requests.exceptions.ConnectionError("daemon busy"), None)

    container = start_or_skip(factory, label="flaky-db", backoff=0)

    assert container is factory.containers[1]
    assert factory.call_count == 2
    # Only the failed first attempt is torn down.
    assert factory.containers[0].stop_calls == 1
    assert factory.containers[1].stop_calls == 0
    assert factory.stop_calls == 1


def test_timeout_skips_without_retry():
    """A readiness timeout is not transient — no second 120s wait."""
    factory = RecordingFactory(TimeoutError("container did not become ready"))

    with pytest.raises(pytest.skip.Exception) as ei:
        start_or_skip(factory, label="slow-db", backoff=0)

    assert "slow-db" in ei.value.msg
    assert "TimeoutError" in ei.value.msg
    assert "container did not become ready" in ei.value.msg
    assert factory.call_count == 1
    assert factory.stop_calls == 1


def test_builtin_connection_error_is_retried_like_a_transport_error():
    """Testcontainers' port-publish race is transient and must get the retry.

    ``DockerClient.get_exposed_port`` raises the BUILTIN ``ConnectionError``
    ("Port mapping for container ... is not available") when the reaper races
    its own port publish. That class is deliberately asserted here to be outside
    the requests hierarchy: it is the whole reason a separate arm is needed, and
    a future refactor that dropped it would send this race back to the
    skip-immediately arm — where it produced an all-skipped module that looked
    exactly like a host with no Docker.
    """
    assert not issubclass(ConnectionError, requests.exceptions.RequestException)

    factory = RecordingFactory(
        ConnectionError("Port mapping for container abc is not available"), None
    )

    container = start_or_skip(factory, label="racing-db", backoff=0)

    assert container is factory.containers[1]
    assert factory.call_count == 2
    assert factory.containers[0].stop_calls == 1
    assert factory.containers[1].stop_calls == 0


def test_builtin_connection_error_twice_skips_after_two_attempts():
    """The retry is bounded for the race exactly as it is for a transport error."""
    factory = RecordingFactory(
        ConnectionError("port mapping not available"),
        ConnectionError("still not available"),
    )

    with pytest.raises(pytest.skip.Exception) as ei:
        start_or_skip(factory, label="racing-db", backoff=0)

    assert "racing-db" in ei.value.msg
    assert "ConnectionError" in ei.value.msg
    assert "still not available" in ei.value.msg
    assert factory.call_count == 2
    assert factory.stop_calls == 2


def test_a_host_without_a_docker_engine_still_skips_on_the_first_attempt():
    """No engine is not a race — it must not buy a second attempt.

    ``docker.from_env()`` raises ``DockerException`` when no daemon answers, and
    that is neither a ``RequestException`` nor a ``ConnectionError``, so it lands
    in the skip-immediately arm. Asserted so widening the retry class never
    quietly starts charging Docker-less contributors a backoff per fixture.
    """
    factory = RecordingFactory(
        docker_errors.DockerException("Error while fetching server API version")
    )

    with pytest.raises(pytest.skip.Exception) as ei:
        start_or_skip(factory, label="no-engine-db", backoff=0)

    assert "DockerException" in ei.value.msg
    assert factory.call_count == 1
    assert factory.stop_calls == 1


def test_image_not_found_skips_without_retry():
    """``ImageNotFound`` is a ``RequestException`` subclass and must not retry.

    This is the case that proves the ordered ``except`` chain: a tuple-based
    implementation would pull a missing image into the retry arm and pay a
    second full readiness wait for an error that can never clear.
    """
    factory = RecordingFactory(docker_errors.ImageNotFound("no such image: nope:1"))

    with pytest.raises(pytest.skip.Exception) as ei:
        start_or_skip(factory, label="missing-image-db", backoff=0)

    assert "missing-image-db" in ei.value.msg
    assert "ImageNotFound" in ei.value.msg
    assert "no such image: nope:1" in ei.value.msg
    assert factory.call_count == 1
    assert factory.stop_calls == 1


# ---------------------------------------------------------------------------
# docker_cli_unavailable_reason — the three ways "no docker" can be wrong
# ---------------------------------------------------------------------------


def _docker_on_path(monkeypatch) -> None:
    scoped(monkeypatch, _container_support, "shutil", which=lambda _name: "/usr/bin/docker")


def _completed(returncode: int, stderr: str = "") -> subprocess.CompletedProcess:
    return subprocess.CompletedProcess(["docker", "info"], returncode, stdout="", stderr=stderr)


def test_docker_probe_names_a_missing_cli(monkeypatch):
    scoped(monkeypatch, _container_support, "shutil", which=lambda _name: None)

    assert docker_cli_unavailable_reason() == "docker CLI not on PATH"


def test_docker_probe_names_a_timeout_apart_from_an_absent_daemon(monkeypatch):
    """The #820 case: a daemon that is slow to answer must not read as no daemon."""
    _docker_on_path(monkeypatch)

    def slow_run(argv, **kwargs):
        raise subprocess.TimeoutExpired(argv, kwargs["timeout"])

    scoped(monkeypatch, _container_support, "subprocess", run=slow_run)

    reason = docker_cli_unavailable_reason(timeout=7)

    assert reason is not None
    assert "timed out after 7s" in reason
    assert "not reachable" not in reason


def test_docker_probe_names_an_unreachable_daemon_by_its_last_line(monkeypatch):
    _docker_on_path(monkeypatch)
    stderr = (
        "Client: Docker Engine - Community\n"
        "Cannot connect to the Docker daemon at unix:///var/run/docker.sock\n"
    )
    scoped(
        monkeypatch,
        _container_support,
        "subprocess",
        run=lambda argv, **kwargs: _completed(1, stderr),
    )

    reason = docker_cli_unavailable_reason()

    assert reason == (
        "docker daemon not reachable: "
        "Cannot connect to the Docker daemon at unix:///var/run/docker.sock"
    )


def test_docker_probe_is_silent_when_the_cli_works(monkeypatch):
    _docker_on_path(monkeypatch)
    scoped(monkeypatch, _container_support, "subprocess", run=lambda argv, **kwargs: _completed(0))

    assert docker_cli_unavailable_reason() is None


# ---------------------------------------------------------------------------
# require_container_runtime — the one readiness check of a Docker-backed fixture
# ---------------------------------------------------------------------------


def _runtime_answers(monkeypatch, *answers: bool) -> list[float]:
    """``docker info`` answers per *answers* in turn; returns the deadlines it was given."""
    _docker_on_path(monkeypatch)
    queue = list(answers)
    deadlines: list[float] = []

    def run(argv, **kwargs):
        assert argv == ["docker", "info"], argv
        deadlines.append(kwargs["timeout"])
        if queue.pop(0):
            return _completed(0)
        raise subprocess.TimeoutExpired(argv, kwargs["timeout"])

    scoped(monkeypatch, _container_support, "subprocess", run=run)
    return deadlines


def test_a_runtime_that_does_not_answer_is_named_as_the_cause(monkeypatch):
    deadlines = _runtime_answers(monkeypatch, False)

    with pytest.raises(ContainerRuntimeNotAnswering) as caught:
        require_container_runtime(deadline=7)

    assert deadlines == [7]
    assert "the container runtime is the cause" in str(caught.value)
    assert "timed out after 7s" in str(caught.value)


def test_a_runtime_that_answers_returns(monkeypatch):
    deadlines = _runtime_answers(monkeypatch, True)

    require_container_runtime()

    assert deadlines == [DOCKER_CLI_PROBE_TIMEOUT]


def test_a_service_that_answers_after_the_runtime_returns(monkeypatch):
    _runtime_answers(monkeypatch, True)
    probe = CountingProbe(failures=2)

    require_container_runtime(probe, "postgres")

    assert probe.calls == 3


def test_a_silent_service_on_a_silent_runtime_is_the_runtimes_failure(monkeypatch):
    _runtime_answers(monkeypatch, True, False)
    probe = CountingProbe(failures=None, error=ConnectionRefusedError("port not published"))

    with pytest.raises(ContainerRuntimeNotAnswering) as caught:
        require_container_runtime(probe, "postgres", service_timeout=0.05)

    assert "the container runtime is the cause" in str(caught.value)
    assert "postgres did not answer meanwhile" in str(caught.value)


def test_a_silent_service_on_an_answering_runtime_is_the_services_failure(monkeypatch):
    _runtime_answers(monkeypatch, True, True)
    probe = CountingProbe(failures=None, error=ConnectionRefusedError("port not published"))

    with pytest.raises(AssertionError) as caught:
        require_container_runtime(probe, "postgres", service_timeout=0.05)

    assert not isinstance(caught.value, ContainerRuntimeNotAnswering)
    assert "postgres" in str(caught.value)


def test_a_runtime_command_carries_no_budget_of_its_own(monkeypatch):
    calls = _recording_run(monkeypatch, _completed(0))

    runtime_command("rm", "-f", "c1", capture_output=True)

    assert calls == [(["docker", "rm", "-f", "c1"], {"capture_output": True})]
    with pytest.raises(TypeError, match="takes no timeout"):
        runtime_command("ps", timeout=60)


_IMAGE = "example/image:1.0"


def _image_presence(monkeypatch, *answers: bool) -> None:
    """Answer ``is_image_present`` from *answers*, one per call, in order."""
    remaining = list(answers)
    monkeypatch.setattr(_container_support, "is_image_present", lambda _ref: remaining.pop(0))


def _recording_run(monkeypatch, result) -> list[tuple[list[str], dict]]:
    """Replace ``subprocess.run``: record each call, then return or raise *result*."""
    calls: list[tuple[list[str], dict]] = []

    def fake_run(argv, **kwargs):
        calls.append((argv, kwargs))
        if isinstance(result, BaseException):
            raise result
        return result

    scoped(monkeypatch, _container_support, "subprocess", run=fake_run)
    return calls


def test_ensure_image_leaves_a_present_image_alone(monkeypatch):
    _image_presence(monkeypatch, True)
    calls = _recording_run(monkeypatch, _completed(0))

    ensure_image(_IMAGE)

    assert calls == []


def test_ensure_image_pulls_an_absent_image_once(monkeypatch):
    _image_presence(monkeypatch, False, True)
    calls = _recording_run(monkeypatch, _completed(0))

    ensure_image(_IMAGE, budget=42.0)

    assert [argv for argv, _ in calls] == [["docker", "pull", _IMAGE]]
    assert calls[0][1]["timeout"] == 42.0


def test_ensure_image_names_the_pull_and_its_elapsed_time_on_failure(monkeypatch):
    _image_presence(monkeypatch, False)
    stderr = "Pulling from library/example\nError response from daemon: manifest unknown\n"
    _recording_run(monkeypatch, _completed(1, stderr))

    with pytest.raises(AssertionError) as raised:
        ensure_image(_IMAGE)

    message = str(raised.value)
    assert message.startswith(f"pulling {_IMAGE} failed after ")
    assert message.endswith("Error response from daemon: manifest unknown")


def test_ensure_image_names_the_budget_when_the_pull_times_out(monkeypatch):
    _image_presence(monkeypatch, False)
    _recording_run(monkeypatch, subprocess.TimeoutExpired(["docker", "pull", _IMAGE], 7.0))

    with pytest.raises(AssertionError) as raised:
        ensure_image(_IMAGE, budget=7.0)

    message = str(raised.value)
    assert message.startswith(f"pulling {_IMAGE} failed after ")
    assert "7s pull budget" in message


# ---------------------------------------------------------------------------
# wait_until_ready
# ---------------------------------------------------------------------------


class CountingProbe:
    """A probe that raises *failures* times before it starts succeeding.

    ``failures=None`` never succeeds, which is the case the deadline is for.
    Spelling it as ``None`` rather than a large count matters: a counted probe
    with no pause between attempts exhausts any plausible count long before a
    short deadline expires, and the test would then be asserting the success
    path under a name that promises the failure one.
    """

    def __init__(self, failures: int | None, error: BaseException | None = None):
        self.remaining = failures
        self.error = error or ConnectionResetError("connection reset by peer")
        self.calls = 0

    def __call__(self) -> None:
        self.calls += 1
        if self.remaining is None:
            raise self.error
        if self.remaining > 0:
            self.remaining -= 1
            raise self.error


@pytest.mark.parametrize(
    ("failures", "calls"),
    [
        pytest.param(0, 1, id="answers-at-once"),
        pytest.param(2, 3, id="answers-on-the-third-try"),
    ],
)
def test_a_probe_is_called_until_it_answers(failures, calls):
    probe = CountingProbe(failures=failures)

    wait_until_ready(probe, "mongodb", interval=0.0)

    assert probe.calls == calls


def test_a_probe_that_never_answers_fails_with_the_label_and_the_last_cause():
    probe = CountingProbe(failures=None, error=ConnectionRefusedError("port not published"))

    with pytest.raises(AssertionError) as caught:
        wait_until_ready(probe, "mongodb-seed", timeout=0.05, interval=0.0)

    message = str(caught.value)
    assert "mongodb-seed" in message
    assert "ConnectionRefusedError" in message
    assert "port not published" in message


# ---------------------------------------------------------------------------
# wait_until_ready — liveness and progress
# ---------------------------------------------------------------------------


class FakeStartedContainer:
    """A stand-in for a started container, driven line by line by the test.

    ``log_lines`` is consumed one entry per read, so a test spells out exactly
    what the subject was doing while the wait watched it: a new line is a boot
    still making progress, a repeat is a subject sitting there quiet. ``status``
    is read the same way and can be changed mid-run to stop the container.
    """

    #: The id the daemon knows it by; :func:`started_daemon` serves it back.
    id = "c0ffee"

    def __init__(self, log_lines: list[bytes], status: str = "running"):
        self.log_lines = list(log_lines)
        self.status = status
        self.attrs = {"State": {"ExitCode": 137, "Error": ""}}
        self.reads = 0
        self.last_tail: bytes = b""

    # -- the docker-py surface ``_container_liveness`` uses ------------------

    def reload(self) -> None:
        self.reads += 1

    # The docker-py surface this stands in for is asked for a tail size by keyword.
    def logs(self, tail: int = 0) -> bytes:  # noqa: ARG002
        if self.log_lines:
            self.last_tail = self.log_lines.pop(0)
        return self.last_tail

    # -- the testcontainers surface ----------------------------------------

    def get_wrapped_container(self) -> "FakeStartedContainer":
        return self


@pytest.fixture
def started_daemon(monkeypatch):
    """Serve a :class:`FakeStartedContainer` back from the daemon by its id.

    The wait reads liveness on a docker client of its own, asking it for the
    container by id; this answers that lookup with the very double the test
    built, so the test still spells out what the container does line by line.

    Returns:
        A callable that takes the double, registers it, and returns it.
    """
    served: dict[str, FakeStartedContainer] = {}

    class _Daemon:
        def __init__(self) -> None:
            self.containers = self

        def get(self, container_id: str) -> FakeStartedContainer:
            return served[container_id]

        def close(self) -> None:
            pass

    monkeypatch.setattr("docker.from_env", lambda *, timeout: _Daemon())

    def serve(container: FakeStartedContainer) -> FakeStartedContainer:
        served[container.id] = container
        return container

    return serve


def test_a_container_that_keeps_logging_outlives_the_quiet_budget(started_daemon):
    """The regression this whole signal exists for.

    The probe fails for far more rounds than ``timeout`` alone would allow, but
    the container is visibly still booting the whole time, so the wait stays
    with it and sees the subject come up. Measured as a fixed window this run
    would have failed on a slow machine while the subject was still working.
    """
    probe = CountingProbe(failures=10, error=ConnectionRefusedError("connection refused"))
    container = started_daemon(FakeStartedContainer([f"line {n}".encode() for n in range(20)]))

    wait_until_ready(probe, "mongodb", timeout=0.05, interval=0.0, container=container)

    assert probe.calls == 11


def test_a_quiet_container_still_gives_up_after_the_quiet_budget(started_daemon):
    probe = CountingProbe(failures=None, error=ConnectionRefusedError("connection refused"))
    container = started_daemon(FakeStartedContainer([b"the one and only line"]))

    with pytest.raises(AssertionError) as caught:
        wait_until_ready(probe, "mongodb", timeout=0.05, interval=0.0, container=container)

    assert "without visible progress" in str(caught.value)


def test_a_container_that_exited_fails_at_once_with_its_exit_code(started_daemon):
    """A dead subject must not be reported in the words of a slow one."""
    probe = CountingProbe(failures=None, error=ConnectionRefusedError("connection refused"))
    container = started_daemon(FakeStartedContainer([b"crashing"], status="exited"))

    with pytest.raises(AssertionError) as caught:
        wait_until_ready(probe, "mongodb", timeout=30.0, interval=0.0, container=container)

    message = str(caught.value)
    assert "'exited'" in message
    assert "exit code: 137" in message
    assert probe.calls == 1


def test_an_exited_container_is_its_own_failure_type(started_daemon):
    """The one ending a caller can act on: only a fresh container can differ."""
    probe = CountingProbe(failures=None, error=ConnectionRefusedError("connection refused"))
    container = started_daemon(FakeStartedContainer([b"crashing"], status="exited"))

    with pytest.raises(ContainerExitedError):
        wait_until_ready(probe, "mongodb", timeout=30.0, interval=0.0, container=container)


def test_a_running_container_that_never_answers_is_not_reported_as_exited(started_daemon):
    """Rebuilding the same live container would change nothing, so the type says so."""
    probe = CountingProbe(failures=None, error=ConnectionRefusedError("connection refused"))
    container = started_daemon(FakeStartedContainer([b"the one and only line"]))

    with pytest.raises(AssertionError) as caught:
        wait_until_ready(probe, "mongodb", timeout=0.05, interval=0.0, container=container)

    assert not isinstance(caught.value, ContainerExitedError)


def test_a_running_container_that_never_answers_names_its_log_tail(started_daemon):
    """Its own last words are where a reader looks next, whether it exited or not."""
    probe = CountingProbe(failures=None, error=ConnectionRefusedError("connection refused"))
    container = started_daemon(FakeStartedContainer([b"loading embedder on cpu"]))

    with pytest.raises(AssertionError) as caught:
        wait_until_ready(probe, "qmd sidecar", timeout=0.05, interval=0.0, container=container)

    message = str(caught.value)
    assert "without visible progress" in message
    assert "last log lines:\nloading embedder on cpu" in message
    assert "exit code" not in message


def test_a_chatty_container_that_never_answers_still_hits_the_ceiling(started_daemon):
    """Progress may extend the wait, never remove its end."""
    probe = CountingProbe(failures=None, error=ConnectionRefusedError("connection refused"))
    container = started_daemon(FakeStartedContainer([f"line {n}".encode() for n in range(10_000)]))

    with pytest.raises(AssertionError) as caught:
        wait_until_ready(
            probe, "mongodb", timeout=30.0, interval=0.0, container=container, ceiling=0.05
        )

    assert "ceiling" in str(caught.value)


def test_a_port_that_never_opened_is_reported_apart_from_one_that_refused_the_probe():
    refused = CountingProbe(failures=None, error=ConnectionRefusedError("connection refused"))
    with pytest.raises(AssertionError) as caught:
        wait_until_ready(refused, "mongodb", timeout=0.05, interval=0.0)
    assert "nothing ever listened on the port" in str(caught.value)

    rejected = CountingProbe(failures=None, error=RuntimeError("auth failed"))
    with pytest.raises(AssertionError) as caught:
        wait_until_ready(rejected, "mongodb", timeout=0.05, interval=0.0)
    assert "would not serve the probe" in str(caught.value)


def test_a_wrapped_refusal_is_still_read_as_a_port_that_never_opened():
    """pymongo reports a refused port as a selection timeout, not as a refusal."""
    wrapped = RuntimeError(
        "localhost:56557: [Errno 61] Connection refused (configured timeouts: ...)"
    )
    probe = CountingProbe(failures=None, error=wrapped)

    with pytest.raises(AssertionError) as caught:
        wait_until_ready(probe, "mongodb", timeout=0.05, interval=0.0)

    assert "nothing ever listened on the port" in str(caught.value)


def test_a_foreign_listener_on_the_port_ends_the_wait_at_once_as_its_own_type(started_daemon):
    """Another process answers on the published port: no wait reaches the subject."""
    probe = CountingProbe(failures=None, error=ForeignListenerError("an HTTP reply"))
    container = started_daemon(FakeStartedContainer([f"line {n}".encode() for n in range(20)]))

    with pytest.raises(ForeignListenerError) as caught:
        wait_until_ready(probe, "mongodb", timeout=30.0, interval=0.0, container=container)

    message = str(caught.value)
    assert "a foreign listener answered on the published port" in message
    assert "an HTTP reply" in message
    assert "would not serve the probe" not in message
    assert probe.calls == 1
    assert not isinstance(caught.value, ContainerExitedError)


def test_a_refused_while_ready_contradiction_ends_the_wait_at_once_as_its_own_type(
    started_daemon,
):
    """The subject logged ready and its port refuses: the wait names that, not a stall."""
    contradiction = PublishedPortContradiction(
        "started and logged ready, but the published port 127.0.0.1:8181 still refused "
        "connections 12.0s after a probe first saw the ready line"
    )
    probe = CountingProbe(failures=None, error=contradiction)
    container = started_daemon(FakeStartedContainer([f"line {n}".encode() for n in range(20)]))

    with pytest.raises(PublishedPortContradiction) as caught:
        wait_until_ready(probe, "qmd sidecar", timeout=30.0, interval=0.0, container=container)

    message = str(caught.value)
    assert type(caught.value) is PublishedPortContradiction
    assert "still refused connections" in message
    assert "127.0.0.1:8181" in message
    assert "nothing ever listened on the port" not in message
    assert probe.calls == 1
    assert not isinstance(caught.value, ForeignListenerError | ContainerExitedError)


def test_a_foreign_listener_is_a_published_port_contradiction():
    assert issubclass(ForeignListenerError, PublishedPortContradiction)


def test_an_unreadable_container_leaves_the_wait_on_the_probe_alone():
    """A daemon too busy to answer is the condition this wait sits through."""

    class UnreadableContainer:
        def get_wrapped_container(self):
            raise RuntimeError("daemon busy")

    probe = CountingProbe(failures=2)

    wait_until_ready(probe, "mongodb", timeout=30.0, interval=0.0, container=UnreadableContainer())

    assert probe.calls == 3


# RuntimeContainer: a container known only by name, read through the runtime CLI


def _fake_runtime(monkeypatch, *, inspect: subprocess.CompletedProcess, logs=None) -> list:
    """Answer ``<runtime> inspect`` / ``<runtime> logs`` with canned results; record argv.

    A ``logs`` call asked for one merged stream gets its canned stdout and stderr
    back as that stream, stdout first.
    """
    calls: list[list[str]] = []

    def fake_run(argv, **kwargs):
        calls.append(list(argv))
        if argv[1] == "inspect":
            return inspect
        if kwargs.get("stderr") == subprocess.STDOUT:
            return subprocess.CompletedProcess(
                argv, logs.returncode, stdout=logs.stdout + logs.stderr, stderr=None
            )
        return logs

    scoped(monkeypatch, _container_support, "subprocess", run=fake_run)
    return calls


def test_a_named_runtime_container_reads_state_and_log_tail(monkeypatch):
    inspect_json = '[{"State": {"Status": "exited", "ExitCode": 3, "Error": ""}}]'
    calls = _fake_runtime(
        monkeypatch,
        inspect=subprocess.CompletedProcess([], 0, stdout=inspect_json.encode(), stderr=b""),
        logs=subprocess.CompletedProcess([], 0, stdout=b"booting\n", stderr=b"index failed\n"),
    )
    container = RuntimeContainer("deploy-qmd", runtime="podman")

    wrapped = container.get_wrapped_container()
    wrapped.reload()

    assert wrapped is container
    assert container.status == "exited"
    assert container.attrs["State"]["ExitCode"] == 3
    assert container.logs(tail=7) == b"booting\nindex failed\n"
    assert calls[0][:2] == ["podman", "inspect"] and calls[0][-1] == "deploy-qmd"
    assert calls[1] == ["podman", "logs", "--tail", "7", "deploy-qmd"]


def test_a_named_runtime_container_returns_the_whole_merged_log(monkeypatch):
    """No tail is the whole log, as one stream: an offset into it stays a fixed point."""
    calls: list[tuple[list[str], dict]] = []

    def fake_run(argv, **kwargs):
        calls.append((list(argv), kwargs))
        return subprocess.CompletedProcess(argv, 0, stdout=b"booting\nindex failed\n")

    scoped(monkeypatch, _container_support, "subprocess", run=fake_run)

    assert RuntimeContainer("deploy-qmd").logs() == b"booting\nindex failed\n"
    argv, kwargs = calls[0]
    assert argv == ["docker", "logs", "deploy-qmd"]
    assert kwargs["stdout"] == subprocess.PIPE
    assert kwargs["stderr"] == subprocess.STDOUT


def test_an_unknown_named_container_is_unreadable_not_dead(monkeypatch):
    """A name the runtime does not know yet is not a verdict; the wait sits on the probe."""
    _fake_runtime(
        monkeypatch,
        inspect=subprocess.CompletedProcess(
            [], 1, stdout=b"[]", stderr=b"Error: No such object: deploy-qmd"
        ),
    )
    probe = CountingProbe(failures=2)

    wait_until_ready(
        probe,
        "qmd sidecar",
        timeout=30.0,
        interval=0.0,
        container=RuntimeContainer("deploy-qmd"),
    )

    assert probe.calls == 3


# container_state: one line for what a started container is doing


class _FakeDockerClient:
    """Answers ``containers.get`` with a scripted ``State`` or error and records the call."""

    def __init__(self, state: dict | None = None, error: Exception | None = None):
        self._state = state
        self._error = error
        self.asked: list[str] = []
        self.closed = False
        self.containers = self

    def get(self, container_id: str):
        self.asked.append(container_id)
        if self._error is not None:
            raise self._error
        return SimpleNamespace(attrs={"State": self._state})

    def close(self) -> None:
        self.closed = True


@pytest.mark.parametrize(
    ("state", "error", "expected"),
    [
        ({"Status": "running", "ExitCode": 0, "OOMKilled": False}, None, "running"),
        ({"Status": "paused", "ExitCode": 0, "OOMKilled": False}, None, "paused"),
        ({"Status": "exited", "ExitCode": 1, "OOMKilled": False}, None, "exited (code 1)"),
        (
            {"Status": "exited", "ExitCode": 137, "OOMKilled": True},
            None,
            "exited (code 137, out of memory)",
        ),
        ({"Status": "dead", "ExitCode": 255, "OOMKilled": False}, None, "dead (code 255)"),
        (None, docker_errors.NotFound("No such container: c0ffee"), "gone"),
        (
            None,
            requests.exceptions.ReadTimeout("read timed out"),
            "unreadable (ReadTimeout: read timed out)",
        ),
    ],
    ids=["running", "paused", "exited", "oom-killed", "dead", "gone", "slow-daemon"],
)
def test_container_state_says_what_the_daemon_says_in_one_line(monkeypatch, state, error, expected):
    """The daemon's state comes back as one line, read on a bounded client of its own."""
    client = _FakeDockerClient(state=state, error=error)
    timeouts: list[float] = []

    def from_env(*, timeout):
        timeouts.append(timeout)
        return client

    monkeypatch.setattr("docker.from_env", from_env)
    container = SimpleNamespace(get_wrapped_container=lambda: SimpleNamespace(id="c0ffee"))

    assert container_state(container, timeout=4.0) == expected
    assert client.asked == ["c0ffee"]
    assert timeouts == [4.0]
    assert client.closed


def test_a_liveness_read_is_bounded_by_the_state_timeout(monkeypatch):
    """The wait reads liveness on a client bounded like :func:`container_state`'s.

    A daemon that does not answer in time costs one bounded read and leaves the
    wait on the probe alone, as an unreadable container does.
    """
    client = _FakeDockerClient(error=requests.exceptions.ReadTimeout("read timed out"))
    timeouts: list[float] = []

    def from_env(*, timeout):
        timeouts.append(timeout)
        return client

    monkeypatch.setattr("docker.from_env", from_env)
    container = SimpleNamespace(get_wrapped_container=lambda: SimpleNamespace(id="c0ffee"))
    probe = CountingProbe(failures=2)

    wait_until_ready(probe, "mongodb", timeout=30.0, interval=0.0, container=container)

    assert probe.calls == 3
    assert timeouts == [CONTAINER_STATE_TIMEOUT]
    assert client.asked == ["c0ffee", "c0ffee"]
    assert client.closed


# ---------------------------------------------------------------------------
# probe_published_port — what answers on a published port
# ---------------------------------------------------------------------------

#: A hang ceiling for one probe of a loopback listener this module started; a
#: probe that answers takes a fraction of it.
_PORT_PROBE_CEILING = CONTAINER_STATE_TIMEOUT


@contextmanager
def _raw_listener(reply: bytes) -> Iterator[int]:
    """A loopback listener that reads each request, writes *reply* and closes."""
    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server.bind(("127.0.0.1", 0))
    server.listen()

    def serve() -> None:
        with suppress(OSError):
            while True:
                conn, _ = server.accept()
                with conn:
                    conn.recv(1024)
                    conn.sendall(reply)

    thread = Thread(target=serve, daemon=True)
    thread.start()
    try:
        yield server.getsockname()[1]
    finally:
        with suppress(OSError):
            server.shutdown(socket.SHUT_RDWR)
        server.close()
        thread.join(timeout=_PORT_PROBE_CEILING)
        assert not thread.is_alive()


@contextmanager
def _held_listener(reply: bytes) -> Iterator[int]:
    """A loopback listener that writes *reply* and keeps the connection open."""
    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server.bind(("127.0.0.1", 0))
    server.listen()
    held: list[socket.socket] = []

    def serve() -> None:
        with suppress(OSError):
            while True:
                conn, _ = server.accept()
                held.append(conn)
                conn.recv(1024)
                conn.sendall(reply)

    thread = Thread(target=serve, daemon=True)
    thread.start()
    try:
        yield server.getsockname()[1]
    finally:
        with suppress(OSError):
            server.shutdown(socket.SHUT_RDWR)
        server.close()
        for conn in held:
            conn.close()
        thread.join(timeout=_PORT_PROBE_CEILING)
        assert not thread.is_alive()


#: The read timeout given a probe whose expiry is the test's subject: a small
#: fraction of the hang ceiling, so the test spends little of it.
_HELD_READ_TIMEOUT = _PORT_PROBE_CEILING / 20


@contextmanager
def _http_server(handler: type[BaseHTTPRequestHandler]) -> Iterator[int]:
    """An HTTP server on a loopback port, answering with *handler*."""
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = Thread(target=server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
    thread.start()
    try:
        yield server.server_port
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=_PORT_PROBE_CEILING)


class _SilentHandler(BaseHTTPRequestHandler):
    """Implements no method, so every request is answered ``501``."""

    def log_message(self, *args: object) -> None:
        pass


class _OkHandler(_SilentHandler):
    def do_GET(self) -> None:
        body = b'{"status": "ok"}'
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def test_a_closed_port_is_read_as_refused(reserve_port):
    answer = probe_published_port(reserve_port(), timeout=_PORT_PROBE_CEILING)

    assert answer == PortAnswer(kind="refused", status=None, head=b"")


def test_a_listener_that_is_not_http_is_read_as_foreign_and_quoted():
    with _raw_listener(b"ACK\n") as port:
        answer = probe_published_port(port, timeout=_PORT_PROBE_CEILING)

    assert answer == PortAnswer(kind="foreign", status=None, head=b"ACK\n")


def test_a_foreign_line_on_a_held_connection_is_read_as_foreign_and_quoted():
    with _held_listener(b"ACK\n") as port:
        answer = probe_published_port(port, timeout=_PORT_PROBE_CEILING)

    assert answer == PortAnswer(kind="foreign", status=None, head=b"ACK\n")


def test_bytes_read_before_a_held_connection_times_out_are_classified():
    with _held_listener(b"ACK") as port:
        answer = probe_published_port(port, timeout=_HELD_READ_TIMEOUT)

    assert answer == PortAnswer(kind="foreign", status=None, head=b"ACK")


def test_a_held_connection_that_writes_nothing_times_out():
    with _held_listener(b"") as port, pytest.raises(TimeoutError):
        probe_published_port(port, timeout=_HELD_READ_TIMEOUT)


def test_a_listener_that_closes_without_a_byte_is_read_as_refused():
    with _raw_listener(b"") as port:
        answer = probe_published_port(port, timeout=_PORT_PROBE_CEILING)

    assert answer.kind == "refused"


@pytest.mark.parametrize(
    ("handler", "status"),
    [
        pytest.param(_SilentHandler, 501, id="no-such-method"),
        pytest.param(_OkHandler, 200, id="healthy"),
    ],
)
def test_an_http_listener_is_read_as_http_with_its_status(handler, status):
    with _http_server(handler) as port:
        answer = probe_published_port(port, timeout=_PORT_PROBE_CEILING)

    assert answer.kind == "http"
    assert answer.status == status
    assert answer.head.startswith(b"HTTP/")


# ---------------------------------------------------------------------------
# published_port_contradiction — an answer read against the ready line
# ---------------------------------------------------------------------------

_REFUSED = PortAnswer(kind="refused")
_FOREIGN = PortAnswer(kind="foreign", head=b"ACK\n")
_HTTP = PortAnswer(kind="http", status=503, head=b"HTTP/1.1 503 Service Unavailable\r\n")

#: Seconds since the first probe that saw the ready line: not logged yet, just
#: logged, half the settle window, and the whole of it.
_NOT_READY = None
_JUST_READY = 0.0
_SETTLING = PUBLISHED_PORT_SETTLE_S / 2
_SETTLED = PUBLISHED_PORT_SETTLE_S


@pytest.mark.parametrize(
    ("answer", "ready_for", "expected"),
    [
        pytest.param(_REFUSED, _NOT_READY, None, id="refused-before-ready"),
        pytest.param(_REFUSED, _JUST_READY, None, id="refused-as-ready-is-logged"),
        pytest.param(_REFUSED, _SETTLING, None, id="refused-inside-the-settle-window"),
        pytest.param(
            _REFUSED, _SETTLED, PublishedPortContradiction, id="refused-past-the-settle-window"
        ),
        pytest.param(_FOREIGN, _NOT_READY, ForeignListenerError, id="foreign-before-ready"),
        pytest.param(_FOREIGN, _JUST_READY, ForeignListenerError, id="foreign-after-ready"),
        pytest.param(_HTTP, _NOT_READY, None, id="http-before-ready"),
        pytest.param(_HTTP, _SETTLED, None, id="http-after-ready"),
    ],
)
def test_an_answer_contradicts_the_subject_only_when_it_cannot_be_the_subject(
    answer, ready_for, expected
):
    contradiction = published_port_contradiction(
        answer, host="127.0.0.1", port=8181, ready_for=ready_for
    )

    if expected is None:
        assert contradiction is None
    else:
        assert type(contradiction) is expected
        assert "127.0.0.1:8181" in str(contradiction)


def test_a_foreign_answer_is_quoted():
    contradiction = published_port_contradiction(
        _FOREIGN, host="127.0.0.1", port=8181, ready_for=_NOT_READY
    )

    assert repr(b"ACK\n") in str(contradiction)


def test_a_settled_refusal_says_the_subject_logged_ready():
    contradiction = published_port_contradiction(
        _REFUSED, host="127.0.0.1", port=8181, ready_for=_SETTLED
    )

    message = str(contradiction)
    assert "logged ready" in message
    assert "still refused connections" in message


class _SteppedClock:
    """A clock that reads the next of *readings* each time it is asked."""

    def __init__(self, readings: list[float]) -> None:
        self._readings = list(readings)

    def __call__(self) -> float:
        return self._readings.pop(0)


def test_a_watch_measures_the_refusal_from_the_first_probe_that_saw_the_ready_line(
    reserve_port,
):
    port = reserve_port()
    first_ready = 100.0
    clock = _SteppedClock([50.0, first_ready, first_ready + _SETTLING, first_ready + _SETTLED])
    watch = PublishedPortWatch(port, timeout=_PORT_PROBE_CEILING, clock=clock)

    assert watch.contradiction(logged_ready=False) is None
    assert watch.contradiction(logged_ready=True) is None
    assert watch.contradiction(logged_ready=True) is None
    contradiction = watch.contradiction(logged_ready=True)

    assert type(contradiction) is PublishedPortContradiction
    assert f"127.0.0.1:{port}" in str(contradiction)


def test_docker_api_clients_outwait_a_busy_daemon():
    """docker-py's own 60 s limit failed reads a daemon behind parallel builds
    answers later ("Read timed out", "Docker is not available"). The suite raises
    it for every client the run builds, testcontainers' included."""
    docker = pytest.importorskip("docker")
    client = docker.from_env()
    try:
        assert client.api.timeout == _container_support.DOCKER_API_TIMEOUT
    finally:
        client.close()


def test_the_docker_probe_asks_with_the_long_limit(monkeypatch):
    docker = pytest.importorskip("docker")
    seen: dict[str, object] = {}

    class _Client:
        def ping(self) -> bool:
            return True

    def fake_from_env(**kwargs):
        seen.update(kwargs)
        return _Client()

    monkeypatch.setattr(docker, "from_env", fake_from_env)
    assert _container_support.is_docker_available()
    assert seen["timeout"] == _container_support.DOCKER_API_TIMEOUT
