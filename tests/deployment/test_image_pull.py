"""A compose step that pulls images runs again after a passing registry failure."""

from __future__ import annotations

import ast
import functools
import sys
from pathlib import Path

import pytest

from osprey.deployment import container_lifecycle, image_pull
from osprey.deployment.errors import CapturedProcessError, CapturedProcessTimeout
from osprey.deployment.image_pull import (
    MIN_ATTEMPT_S,
    PULL_RETRY_DELAYS_S,
    run_pulling,
    transient_pull_failure,
)
from osprey.deployment.subprocess_capture import run_captured

UP = ["docker", "compose", "-f", "docker-compose.yml", "up", "--no-build", "-d"]

# What Docker Compose printed in the failed CI start this module exists for.
BAD_GATEWAY = (
    b" Image redis:7.4-alpine Pulling \n"
    b' Image redis:7.4-alpine Error unknown: failed to resolve reference "docker.io/library/'
    b'redis:7.4-alpine": unexpected status from HEAD request to https://registry-1.docker.io'
    b"/v2/library/redis/manifests/7.4-alpine: 502 Bad Gateway\n"
    b'Error response from daemon: unknown: failed to resolve reference "docker.io/library/'
    b'redis:7.4-alpine": unexpected status from HEAD request to https://registry-1.docker.io'
    b"/v2/library/redis/manifests/7.4-alpine: 502 Bad Gateway\n"
)

# What BuildKit printed in a failed CI build of the project image.
BUILD_BAD_GATEWAY = (
    b"#5 [internal] load metadata for docker.io/library/python:3.12-slim\n"
    b"#5 ERROR: unexpected status from HEAD request to https://registry-1.docker.io/v2/library/"
    b"python/manifests/3.12-slim: 502 Bad Gateway\n"
    b"ERROR: failed to build: failed to solve: docker.io/library/python:3.12-slim: failed to "
    b"resolve source metadata for docker.io/library/python:3.12-slim: unexpected status from "
    b"HEAD request to https://registry-1.docker.io/v2/library/python/manifests/3.12-slim: "
    b"502 Bad Gateway\n"
)

# A pull that was denied, as Docker Compose prints it.
DENIED = (
    b" Image acme/private:1 Error pull access denied for acme/private, repository does not "
    b"exist or may require 'docker login': denied: requested access to the resource is denied\n"
)

TRANSIENT = [
    BAD_GATEWAY,
    BUILD_BAD_GATEWAY,
    # Three more from CI logs: the registry's token service failing, on the
    # daemon's line for the reference it could not resolve.
    b'docker: Error response from daemon: unknown: failed to resolve reference "docker.io/'
    b'library/python:3.12-slim": failed to authorize: failed to fetch oauth token: unexpected '
    b"status from POST request to https://auth.docker.io/token: 504 Gateway Timeout\n",
    b"docker: Error response from daemon: error from registry: failed to resolve reference "
    b'"docker.io/library/python:3.11-slim": failed to authorize: failed to fetch oauth token: '
    b"unexpected status from POST request to https://auth.docker.io/token: 500 Internal Server "
    b"Error\n",
    b'docker: Error response from daemon: failed to resolve reference "docker.io/library/'
    b'python:3.12-slim": failed to authorize: failed to fetch oauth token: Post '
    b'"https://auth.docker.io/token": read tcp 10.1.0.173:46902->172.64.144.78:443: read: '
    b"connection reset by peer\n",
    b' Image ghcr.io/bluesky/tiled:0.2.18 Error failed to resolve reference "ghcr.io/bluesky/'
    b'tiled:0.2.18": unexpected status from GET request to https://ghcr.io/v2/bluesky/tiled/'
    b"manifests/0.2.18: 503 Service Unavailable\n",
    # A connection dropped in the middle of a layer, from a CI log: no image, no address
    # of the registry, only the containerd copy that ended.
    b" Image ghcr.io/bluesky/tiled:0.2.18 Pulling \n 217c54e8a037 Downloading 286MB\n"
    b"failed to copy: read tcp 10.0.143.242:47900->185.199.111.154:443: read: connection "
    b"reset by peer\n",
    # Not from our logs: the daemon naming the registry request that failed, with Go's
    # own texts for each cause.
    b'Error response from daemon: Get "https://registry-1.docker.io/v2/": net/http: TLS '
    b"handshake timeout\n",
    b'Error response from daemon: Get "https://registry-1.docker.io/v2/": net/http: request '
    b"canceled while waiting for connection (Client.Timeout exceeded while awaiting headers)\n",
    b'Error response from daemon: Get "https://registry-1.docker.io/v2/": dial tcp '
    b"3.94.224.37:443: i/o timeout\n",
    b'Error response from daemon: Get "https://registry-1.docker.io/v2/": dial tcp: lookup '
    b"registry-1.docker.io on 127.0.0.53:53: read udp 127.0.0.1:41234->127.0.0.53:53: "
    b"i/o timeout\n",
    b'Error response from daemon: Get "https://registry-1.docker.io/v2/": context deadline '
    b"exceeded\n",
    b'Error response from daemon: Get "https://registry-1.docker.io/v2/": EOF\n',
    b'Error response from daemon: Head "https://registry-1.docker.io/v2/library/redis/'
    b'manifests/7.4-alpine": read tcp 10.1.0.4:51234->104.16.99.215:443: read: connection '
    b"reset by peer\n",
    b' Image redis:7.4-alpine Error failed to resolve reference "docker.io/library/'
    b'redis:7.4-alpine": failed to do request: Head "https://registry-1.docker.io/v2/library/'
    b'redis/manifests/7.4-alpine": unexpected EOF\n',
]

PERMANENT = [
    b"Error response from daemon: manifest for redis:7.4-nope not found: manifest unknown: "
    b"manifest unknown\n",
    DENIED,
    b' Image redis:7.4-nope Error failed to resolve reference "docker.io/library/'
    b'redis:7.4-nope": docker.io/library/redis:7.4-nope: not found\n',
    b'Error response from daemon: Head "https://ghcr.io/v2/acme/private/manifests/1": '
    b"unauthorized\n",
    b"Error response from daemon: toomanyrequests: You have reached your unauthenticated pull "
    b"rate limit.\n",
    b' Image redis:7.4-alpine Error failed to resolve reference "docker.io/library/'
    b'redis:7.4-alpine": unexpected status from HEAD request to https://registry-1.docker.io'
    b"/v2/library/redis/manifests/7.4-alpine: 429 Too Many Requests\n",
    b'Error response from daemon: Get "https://mirror.example/v2/": dial tcp: lookup '
    b"mirror.example: no such host\n",
    # A proxy that is not there fails every attempt, whatever its own error says.
    b'Error response from daemon: Get "https://registry-1.docker.io/v2/": proxyconnect tcp: '
    b"dial tcp 10.0.0.1:3128: i/o timeout\n",
    # Podman's refusal, as recorded from a real start (test_registry_auth_diagnostics.py).
    b"creating build container: unable to copy from source docker://python:3.11-slim: "
    b"initializing source docker://python:3.11-slim: fetching manifest 3.11-slim in "
    b"docker.io/library/python: unable to retrieve auth token: invalid username/password: "
    b"unauthorized: incorrect username or password\n",
    b"Error response from daemon: No such image: p-dispatch:local\n",
    b"dependency failed to start: container p-postgres-1 is unhealthy\n",
    # Not a runtime's report of a pull: a container's line, a build step's own
    # download, and a registry-shaped status with no registry named.
    b" Container p-web-1 Error: healthcheck got 502 Bad Gateway\n",
    b'#12 14.31 go: github.com/acme/tool@v1.2.3: Get "https://proxy.golang.org/github.com/acme/'
    b'tool/@v/v1.2.3.mod": dial tcp 142.250.72.17:443: i/o timeout\n',
    b'#12 14.31 go: github.com/acme/tool/v2@v2.0.1: Get "https://proxy.golang.org/github.com/'
    b'acme/tool/v2/@v/v2.0.1.mod": dial tcp 142.250.72.17:443: i/o timeout\n',
    b"#9 3.2 E: Failed to fetch http://deb.debian.org/debian/pool/main/c/curl.deb  "
    b"502  Bad Gateway\n",
    b"Error response from daemon: received unexpected HTTP status: 504 Gateway Timeout\n",
    # The same copy failing on this host, and a build step's own line.
    b"failed to copy: write /var/lib/containerd/ingest/1/data: no space left on device\n",
    b"#12 1.4 rsync: failed to copy: connection reset by peer\n",
    # One image's registry failed in passing, another's pull was denied: the
    # step fails again however the registry answers.
    BAD_GATEWAY + DENIED,
    DENIED + BAD_GATEWAY,
]


class _Steps:
    """Runs one argv per call, failing each in turn with the output it is handed."""

    def __init__(self, tmp_path: Path, *outputs: bytes | None) -> None:
        self.tmp_path = tmp_path
        self.outputs = list(outputs)
        self.argvs: list[list[str]] = []
        self.errors: list[CapturedProcessError] = []
        self.timeouts: list[float | None] = []

    def __call__(self, argv: list[str], *, timeout: float | None = None) -> None:
        self.argvs.append(argv)
        self.timeouts.append(timeout)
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


class _Clock:
    """A monotonic clock the test moves: every wait and every attempt takes its time."""

    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


def test_a_step_with_no_time_limit_is_handed_none() -> None:
    """The run's own signature is all a step without a limit has to accept."""
    argvs: list[list[str]] = []

    def run(argv: list[str]) -> None:
        argvs.append(argv)

    run_pulling(UP, run)

    assert argvs == [UP]


def test_the_time_limit_is_one_budget_for_every_attempt(tmp_path: Path) -> None:
    clock = _Clock()
    steps = _Steps(tmp_path, BAD_GATEWAY, BAD_GATEWAY, None)
    first, second = PULL_RETRY_DELAYS_S

    def run(argv: list[str], *, timeout: float | None = None) -> None:
        try:
            steps(argv, timeout=timeout)
        finally:
            clock.advance(100.0)  # each attempt runs for 100 s

    run_pulling(UP, run, timeout=1800.0, sleep=clock.advance, clock=clock)

    assert steps.timeouts == [1800.0, 1700.0 - first, 1600.0 - first - second]


def test_no_attempt_starts_without_a_useful_remainder(tmp_path: Path) -> None:
    clock = _Clock()
    steps = _Steps(tmp_path, BAD_GATEWAY, None)
    limit = 600.0

    def run(argv: list[str], *, timeout: float | None = None) -> None:
        try:
            steps(argv, timeout=timeout)
        finally:
            # The attempt leaves just under the least a further one needs.
            clock.advance(limit - PULL_RETRY_DELAYS_S[0] - MIN_ATTEMPT_S + 1.0)

    waits: list[float] = []
    with pytest.raises(CapturedProcessError) as raised:
        run_pulling(UP, run, timeout=limit, sleep=waits.append, clock=clock)

    assert steps.argvs == [UP]
    assert waits == []
    assert raised.value is steps.errors[0]


def test_a_later_attempt_stopped_at_the_remainder_reports_the_whole_limit(
    tmp_path: Path,
) -> None:
    clock = _Clock()
    steps = _Steps(tmp_path, BAD_GATEWAY)
    spool = tmp_path / "compose-up-2.log"

    def run(argv: list[str], *, timeout: float | None = None) -> None:
        if steps.outputs:
            try:
                steps(argv, timeout=timeout)
            finally:
                clock.advance(100.0)
        assert timeout is not None and timeout < 1800.0
        raise CapturedProcessTimeout(argv, timeout, spool)

    with pytest.raises(CapturedProcessTimeout) as raised:
        run_pulling(UP, run, timeout=1800.0, sleep=clock.advance, clock=clock)

    assert raised.value.timeout == 1800.0
    assert raised.value.spool_path == spool
    assert "did not finish within 1800s" in str(raised.value)


@pytest.mark.parametrize("output", TRANSIENT)
def test_a_passing_failure_is_named_by_its_line(output: bytes) -> None:
    line = transient_pull_failure(output)

    assert line is not None
    assert line.encode() in output


@pytest.mark.parametrize("output", PERMANENT)
def test_a_lasting_or_unrelated_failure_is_not_a_passing_one(output: bytes) -> None:
    assert transient_pull_failure(output) is None


#: Compose subcommands that fetch an image the host lacks.
_PULLING_VERBS = {"up", "pull"}

DEPLOYMENT = Path(container_lifecycle.__file__).parent


def _words(node: ast.AST) -> set[str]:
    return {
        n.value for n in ast.walk(node) if isinstance(n, ast.Constant) and isinstance(n.value, str)
    }


def _direct_pulling_captures(source: str) -> list[int]:
    """Lines where ``run_captured`` is called directly on an argv that pulls.

    The argv is read from what it runs, not from what its spool is called: a
    direct ``run_captured(argv, ...)`` whose argv, or the value last assigned
    to its name in the same function, holds a pulling compose verb. An argv
    handed over inside a ``functools.partial`` is not a direct call.
    """
    lines: list[int] = []
    for function in ast.walk(ast.parse(source)):
        if not isinstance(function, ast.FunctionDef | ast.AsyncFunctionDef):
            continue
        assigned: dict[str, set[str]] = {}
        for node in ast.walk(function):
            if isinstance(node, ast.Assign):
                for target in node.targets:
                    if isinstance(target, ast.Name):
                        assigned.setdefault(target.id, set()).update(_words(node.value))
        for node in ast.walk(function):
            if not (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id == "run_captured"
                and node.args
            ):
                continue
            argv = node.args[0]
            words = assigned.get(argv.id, set()) if isinstance(argv, ast.Name) else _words(argv)
            if words & _PULLING_VERBS:
                lines.append(node.lineno)
    return sorted(set(lines))


def test_the_guard_finds_a_pulling_step_by_what_it_runs() -> None:
    source = (
        "def start(base_cmd, run_env):\n"
        "    cmd = [*base_cmd, 'up', '-d', '--no-build', 'agent-record']\n"
        "    run_captured(cmd, env=run_env, spool_name='anything')\n"
        "def recreate(web_cmd, services):\n"
        "    cmd = web_cmd + ['up', '-d', '--force-recreate', *services]\n"
        "    run_captured(cmd, spool_name='compose-force-recreate')\n"
        "def clear(base_cmd):\n"
        "    rm_cmd = base_cmd + ['rm', '-f']\n"
        "    run_captured(rm_cmd, spool_name='compose-rm', check=False)\n"
        "def wrapped(cmd):\n"
        "    cmd = cmd + ['pull']\n"
        "    run_pulling(cmd, functools.partial(run_captured, spool_name='compose-web-pull'))\n"
    )

    assert _direct_pulling_captures(source) == [3, 6]


@pytest.mark.parametrize(
    "module", sorted(DEPLOYMENT.rglob("*.py")), ids=lambda p: str(p.relative_to(DEPLOYMENT))
)
def test_every_pulling_compose_step_goes_through_run_pulling(module: Path) -> None:
    """A ``compose up`` or ``pull`` handed straight to ``run_captured`` is never run again."""
    assert _direct_pulling_captures(module.read_text(encoding="utf-8")) == []
