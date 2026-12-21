"""A compose step that pulls images runs again after a passing registry failure."""

from __future__ import annotations

import ast
import functools
import sys
from pathlib import Path

import pytest

from osprey.deployment import container_lifecycle, image_pull
from osprey.deployment.errors import CapturedProcessError, CapturedProcessTimeout
from osprey.deployment.image_pull import PULL_RETRY_DELAYS_S, run_pulling
from osprey.deployment.subprocess_capture import run_captured
from osprey.deployment.web_terminals import provision

UP = ["docker", "compose", "-f", "docker-compose.yml", "up", "--no-build", "-d"]

# What Docker printed in the failed CI start this module exists for.
BAD_GATEWAY = (
    b" Image redis:7.4-alpine Pulling \n"
    b' Image redis:7.4-alpine Error unknown: failed to resolve reference "docker.io/library/'
    b'redis:7.4-alpine": unexpected status from HEAD request to https://registry-1.docker.io'
    b"/v2/library/redis/manifests/7.4-alpine: 502 Bad Gateway\n"
    b'Error response from daemon: unknown: failed to resolve reference "docker.io/library/'
    b'redis:7.4-alpine": unexpected status from HEAD request to https://registry-1.docker.io'
    b"/v2/library/redis/manifests/7.4-alpine: 502 Bad Gateway\n"
)

TRANSIENT = [
    BAD_GATEWAY,
    b"unexpected status from GET request to https://ghcr.io/v2/bluesky/tiled/blobs/sha256:ab: "
    b"503 Service Unavailable\n",
    b"Error response from daemon: received unexpected HTTP status: 504 Gateway Timeout\n",
    b"Error: initializing source docker://redis:7.4-alpine: pinging container registry "
    b"registry-1.docker.io: received unexpected HTTP status: 502 Bad Gateway\n",
    b'Error response from daemon: Get "https://registry-1.docker.io/v2/": net/http: TLS '
    b"handshake timeout\n",
    b'Error response from daemon: Get "https://registry-1.docker.io/v2/": net/http: request '
    b"canceled while waiting for connection (Client.Timeout exceeded while awaiting headers)\n",
    b'Error response from daemon: Get "https://registry-1.docker.io/v2/": dial tcp '
    b"3.94.224.37:443: i/o timeout\n",
    b"error pulling image configuration: read tcp 10.1.0.4:51234->104.16.99.215:443: read: "
    b"connection reset by peer\n",
]

PERMANENT = [
    b"Error response from daemon: manifest for redis:7.4-nope not found: manifest unknown: "
    b"manifest unknown\n",
    b"Error response from daemon: pull access denied for acme/private, repository does not "
    b"exist or may require 'docker login': denied: requested access to the resource is denied\n",
    b'Error response from daemon: Head "https://ghcr.io/v2/acme/private/manifests/1": '
    b"unauthorized\n",
    b"Error response from daemon: toomanyrequests: You have reached your unauthenticated pull "
    b"rate limit.\n",
    b'Error response from daemon: Get "https://mirror.example/v2/": dial tcp: lookup '
    b"mirror.example: no such host\n",
    b"Error response from daemon: No such image: p-dispatch:local\n",
    b"dependency failed to start: container p-postgres-1 is unhealthy\n",
    # A status code outside a registry client's message is not a registry failure.
    b" Container p-web-1 Error: healthcheck got 502 Bad Gateway\n",
]


class _Steps:
    """Runs one argv per call, failing each in turn with the output it is handed."""

    def __init__(self, tmp_path: Path, *outputs: bytes | None) -> None:
        self.tmp_path = tmp_path
        self.outputs = list(outputs)
        self.argvs: list[list[str]] = []
        self.errors: list[CapturedProcessError] = []

    def __call__(self, argv: list[str]) -> None:
        self.argvs.append(argv)
        output = self.outputs.pop(0)
        if output is not None:
            spool = self.tmp_path / f"compose-up-{len(self.argvs)}.log"
            spool.write_bytes(output)
            self.errors.append(CapturedProcessError(argv, 1, spool))
            raise self.errors[-1]


def test_a_step_that_succeeds_runs_once(tmp_path: Path) -> None:
    steps = _Steps(tmp_path, None)
    waits: list[float] = []

    run_pulling(UP, steps, sleep=waits.append)

    assert steps.argvs == [UP]
    assert waits == []


@pytest.mark.parametrize("output", TRANSIENT)
def test_a_passing_registry_failure_is_run_again(tmp_path: Path, output: bytes) -> None:
    steps = _Steps(tmp_path, output, None)
    waits: list[float] = []

    run_pulling(UP, steps, sleep=waits.append)

    assert steps.argvs == [UP, UP]
    assert waits == [PULL_RETRY_DELAYS_S[0]]


def test_the_step_runs_again_after_each_delay_and_no_more(tmp_path: Path) -> None:
    attempts = len(PULL_RETRY_DELAYS_S) + 1
    steps = _Steps(tmp_path, *[BAD_GATEWAY] * attempts)
    waits: list[float] = []

    with pytest.raises(CapturedProcessError) as raised:
        run_pulling(UP, steps, sleep=waits.append)

    assert steps.argvs == [UP] * attempts
    assert waits == list(PULL_RETRY_DELAYS_S)
    # The last attempt's own failure, as it happened: its argv, its exit code,
    # and the file that holds its output.
    assert raised.value is steps.errors[-1]
    assert str(raised.value) == (
        f"Command '{' '.join(UP)}' exited 1 (output: {tmp_path / f'compose-up-{attempts}.log'})"
    )


def test_a_registry_that_recovers_on_the_last_attempt_is_a_success(tmp_path: Path) -> None:
    steps = _Steps(tmp_path, *[BAD_GATEWAY] * len(PULL_RETRY_DELAYS_S), None)

    run_pulling(UP, steps, sleep=lambda _: None)

    assert len(steps.argvs) == len(PULL_RETRY_DELAYS_S) + 1


def test_another_failure_after_a_passing_one_is_raised_at_once(tmp_path: Path) -> None:
    steps = _Steps(tmp_path, BAD_GATEWAY, PERMANENT[0], None)

    with pytest.raises(CapturedProcessError) as raised:
        run_pulling(UP, steps, sleep=lambda _: None)

    assert len(steps.argvs) == 2
    assert raised.value is steps.errors[-1]


@pytest.mark.parametrize("output", PERMANENT)
def test_any_other_failure_is_raised_at_once(tmp_path: Path, output: bytes) -> None:
    steps = _Steps(tmp_path, output, None)
    waits: list[float] = []

    with pytest.raises(CapturedProcessError) as raised:
        run_pulling(UP, steps, sleep=waits.append)

    assert steps.argvs == [UP]
    assert waits == []
    assert raised.value is steps.errors[0]


def test_a_step_stopped_at_its_time_limit_is_not_run_again(tmp_path: Path) -> None:
    spool = tmp_path / "compose-up.log"
    spool.write_bytes(BAD_GATEWAY)
    argvs: list[list[str]] = []

    def run(argv: list[str]) -> None:
        argvs.append(argv)
        raise CapturedProcessTimeout(argv, 1800.0, spool)

    with pytest.raises(CapturedProcessTimeout):
        run_pulling(UP, run, sleep=lambda _: None)

    assert argvs == [UP]


def test_a_verbose_run_with_no_spool_is_not_run_again() -> None:
    """Under --verbose the output went to the terminal; there is nothing to read."""
    argvs: list[list[str]] = []

    def run(argv: list[str]) -> None:
        argvs.append(argv)
        raise CapturedProcessError(argv, 1, None)

    with pytest.raises(CapturedProcessError):
        run_pulling(UP, run, sleep=lambda _: None)

    assert argvs == [UP]


def test_the_retry_says_what_failed_and_where_its_output_is(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    warnings: list[str] = []
    monkeypatch.setattr(
        image_pull.logger, "warning", lambda msg, *args: warnings.append(msg % args)
    )
    steps = _Steps(tmp_path, BAD_GATEWAY, None)

    run_pulling(UP, steps, sleep=lambda _: None)

    (warning,) = warnings
    assert "502 Bad Gateway" in warning
    assert str(tmp_path / "compose-up-1.log") in warning


def test_a_captured_child_that_fails_once_is_run_again(tmp_path: Path) -> None:
    """Through the real capture: the failure is read from the spool the run wrote."""
    marker = tmp_path / "failed-once"
    child = tmp_path / "child.py"
    child.write_text(
        "import pathlib, sys\n"
        f"marker = pathlib.Path({str(marker)!r})\n"
        "if marker.exists():\n"
        "    sys.exit(0)\n"
        "marker.touch()\n"
        "sys.stderr.write('unexpected status from HEAD request to "
        "https://registry-1.docker.io/v2/library/redis/manifests/7.4-alpine: "
        "502 Bad Gateway\\n')\n"
        "sys.exit(1)\n",
        encoding="utf-8",
    )
    cmd = [sys.executable, str(child)]
    waits: list[float] = []

    run_pulling(
        cmd,
        functools.partial(run_captured, spool_name="compose-up", repo_root=tmp_path),
        sleep=waits.append,
    )

    assert waits == [PULL_RETRY_DELAYS_S[0]]
    assert len(list((tmp_path / "var" / "logs").glob("compose-up-*.log"))) == 2


def _direct_captures(module: object) -> list[int]:
    """Lines where a watched ``compose up`` or a ``compose pull`` is captured directly."""
    source = Path(module.__file__).read_text(encoding="utf-8")  # type: ignore[attr-defined]
    lines: list[int] = []
    for node in ast.walk(ast.parse(source)):
        if not (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "run_captured"
        ):
            continue
        watched = any(k.arg is None and ast.unparse(k.value) == "bounds" for k in node.keywords)
        pull = any(k.arg == "spool_name" and "pull" in ast.unparse(k.value) for k in node.keywords)
        if watched or pull:
            lines.append(node.lineno)
    return lines


@pytest.mark.parametrize("module", [container_lifecycle, provision])
def test_every_pulling_compose_step_goes_through_run_pulling(module: object) -> None:
    """A watched ``up`` or a ``pull`` handed straight to ``run_captured`` is never run again."""
    assert _direct_captures(module) == []
