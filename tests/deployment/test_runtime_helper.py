"""Tests for runtime_helper.runtime_env's COMPOSE_PROJECT_NAME pin.

Docker/podman compose namespaces bare-declared named volumes (e.g. the web
terminal's per-user ``<user>-claude-config`` volume) with
``COMPOSE_PROJECT_NAME``, defaulting to ``basename(cwd)`` when unset. That
default is independent of ``compose_generator.resolve_project_name`` — the
project name baked into container labels — so the two can silently diverge.
``runtime_env`` pins ``COMPOSE_PROJECT_NAME`` to the label project name so
every runtime invocation agrees on one project namespace.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

from osprey.deployment import runtime_helper
from osprey.deployment.runtime_helper import (
    get_container_image_id,
    get_image_id,
    runtime_env,
    runtime_reports_absent,
)
from tests._scoped_stdlib import scoped
from tests.deployment._fake_run import completed


def test_runtime_env_pins_compose_project_name_from_config() -> None:
    """COMPOSE_PROJECT_NAME is set to resolve_project_name(config)."""
    config = {"project_name": "proj-a"}
    env = runtime_env(config, base_env={})
    assert env["COMPOSE_PROJECT_NAME"] == "proj-a"


def test_runtime_env_pins_compose_project_name_from_project_root() -> None:
    """Falls back to basename(project_root) just like resolve_project_name."""
    config = {"project_root": "/home/user/my-facility-project"}
    env = runtime_env(config, base_env={})
    assert env["COMPOSE_PROJECT_NAME"] == "my-facility-project"


def test_runtime_env_pins_default_project_name_for_falsy_config() -> None:
    """None or {} config resolves the same 'unnamed-project' default."""
    assert runtime_env(None, base_env={})["COMPOSE_PROJECT_NAME"] == "unnamed-project"
    assert runtime_env({}, base_env={})["COMPOSE_PROJECT_NAME"] == "unnamed-project"


def test_runtime_env_pins_the_observed_project_over_the_config() -> None:
    """An observer's project wins over the one the config would decide."""
    env = runtime_env({"project_name": "proj-b"}, base_env={}, project="proj-a")
    assert env["COMPOSE_PROJECT_NAME"] == "proj-a"


def test_get_ps_command_runs_the_observed_runtime(monkeypatch: pytest.MonkeyPatch) -> None:
    """A given runtime is the ps argv's binary, whatever the setting decides."""
    monkeypatch.setenv("CONTAINER_RUNTIME", "docker")
    cmd = runtime_helper.get_ps_command({}, all_containers=True, runtime="podman")
    assert cmd == ["podman", "ps", "-a", "--format", "json"]


def test_verify_runtime_is_running_asks_the_observed_runtime(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A given runtime is the one asked, whatever the setting decides."""
    monkeypatch.setenv("CONTAINER_RUNTIME", "docker")
    asked: list[list[str]] = []

    def _answer(cmd, **_kwargs):
        asked.append(cmd)
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(runtime_helper, "_await_runtime_answer", _answer)
    assert runtime_helper.verify_runtime_is_running({}, runtime="podman") == (True, "")
    assert asked == [["podman", "ps"]]


# ---------------------------------------------------------------------------
# COMPOSE_IGNORE_ORPHANS -- opt-in, and the default matters as much as the
# opt-in.
#
# A web-terminal deploy issues TWO compose invocations against ONE
# COMPOSE_PROJECT_NAME: the backend services (-f build/services/*.yml) and the
# web stack (-f docker-compose.web.yml). Each therefore sees the other's
# containers as orphans of the shared project and prints a warning naming every
# one of them, twice per deploy. The warning is not actionable there: its
# suggested remedy, `--remove-orphans`, would delete the OTHER stack, which is
# exactly why provision.py forbids that flag on both paths --
# ignore_orphans=True silences it at the source.
#
# The single-stack paths are the mirror image: plain `osprey up` reconciles
# with `up --remove-orphans`, `clean` with `down --remove-orphans`, and docker
# compose HARD-ERRORS on the combination ("cannot combine
# COMPOSE_IGNORE_ORPHANS and --remove-orphans"). A default-on env var breaks
# every one of those deploys outright, so the default-off pin below is a
# regression guard, not a formality.
# ---------------------------------------------------------------------------


def test_runtime_env_does_not_set_ignore_orphans_by_default() -> None:
    """Single-stack deploys pass --remove-orphans; the env var would hard-error."""
    env = runtime_env({"project_name": "proj-a"}, base_env={})
    assert "COMPOSE_IGNORE_ORPHANS" not in env


def test_runtime_env_suppresses_the_orphan_warning_on_request() -> None:
    """The two-invocations-one-project design makes orphans expected, not news."""
    env = runtime_env({"project_name": "proj-a"}, base_env={}, ignore_orphans=True)
    assert env["COMPOSE_IGNORE_ORPHANS"] == "1"


def test_runtime_env_never_mutates_the_base_env() -> None:
    """Both pins land on a copy -- the caller's env is untouched."""
    base: dict[str, str] = {}
    runtime_env({"project_name": "proj-a"}, base_env=base, ignore_orphans=True)
    assert base == {}


# ---------------------------------------------------------------------------
# with_plain_progress -- `--progress plain` only where Docker Compose v2 parses
# it behind the docker CLI.
#
# Compose's default `auto` progress picks its TTY renderer on an interactive
# terminal, which redraws frames with cursor-up and no erase-to-end-of-line.
# Long project/service names wrap, the renderer's line arithmetic goes wrong,
# and frames paint over each other into unreadable garbage. `plain` is
# append-only and cannot garble. `--progress` is a Docker Compose v2 flag, and
# a `podman compose` (or podman's `docker` emulation) may hand it to
# podman-compose, which rejects it -- a hard failure in exchange for cosmetics
# is a bad trade, so the gate reads the PROVIDER, not only the binary name.
#
# It takes a RESOLVED argv rather than a config on purpose: every deploy call
# site reaches its runtime through the `get_runtime_command` name bound in its
# own module, and that binding is the seam the deploy tests monkeypatch. A
# helper that resolved the runtime itself would bypass those patches and run
# live runtime detection inside unit tests.
# ---------------------------------------------------------------------------

_DOCKER_V2 = runtime_helper.ComposeProvider.DOCKER_V2
_PODMAN_COMPOSE = runtime_helper.ComposeProvider.PODMAN_COMPOSE


def test_with_plain_progress_forces_plain_progress_on_docker_compose_v2() -> None:
    assert runtime_helper.with_plain_progress(["docker", "compose"], provider=_DOCKER_V2) == [
        "docker",
        "compose",
        "--progress",
        "plain",
    ]


def test_with_plain_progress_leaves_podman_untouched() -> None:
    for provider in (_DOCKER_V2, _PODMAN_COMPOSE):
        assert runtime_helper.with_plain_progress(["podman", "compose"], provider=provider) == [
            "podman",
            "compose",
        ]


def test_with_plain_progress_never_hands_the_flag_to_podman_compose() -> None:
    """A `docker` argv served by podman-compose (podman's emulation) gets no flag."""
    assert runtime_helper.with_plain_progress(["docker", "compose"], provider=_PODMAN_COMPOSE) == [
        "docker",
        "compose",
    ]


def test_with_plain_progress_adds_nothing_for_an_unprobed_provider() -> None:
    assert runtime_helper.with_plain_progress(["docker", "compose"], provider=None) == [
        "docker",
        "compose",
    ]


def test_with_plain_progress_tolerates_an_empty_argv() -> None:
    """Never index [0] blind -- a runtime stub may hand back an empty list."""
    assert runtime_helper.with_plain_progress([], provider=_DOCKER_V2) == []


def test_with_plain_progress_does_not_resolve_a_runtime_itself(monkeypatch) -> None:
    """The seam guard: it must never call get_runtime_command or probe on its own."""

    def _boom(*args, **kwargs):
        raise AssertionError("with_plain_progress must not resolve the runtime")

    monkeypatch.setattr(runtime_helper, "get_runtime_command", _boom)
    monkeypatch.setattr(runtime_helper, "detect_compose_provider", _boom)
    assert runtime_helper.with_plain_progress(["docker", "compose"], provider=_DOCKER_V2)[:2] == [
        "docker",
        "compose",
    ]


def test_runtime_env_layers_onto_base_env_without_mutating_it() -> None:
    """The pin is added to a copy; the caller's base_env dict is untouched."""
    base_env = {"PATH": "/usr/bin", "SOME_VAR": "1"}
    original = dict(base_env)

    env = runtime_env({"project_name": "proj-a"}, base_env=base_env)

    assert base_env == original  # source dict left untouched
    assert env["PATH"] == "/usr/bin"
    assert env["SOME_VAR"] == "1"
    assert env["COMPOSE_PROJECT_NAME"] == "proj-a"
    assert env is not base_env


def test_runtime_env_defaults_to_os_environ_copy_without_mutating_it() -> None:
    """With no base_env given, os.environ is copied, not mutated in place."""
    sentinel_key = "OSPREY_RUNTIME_ENV_TEST_SENTINEL"
    assert sentinel_key not in os.environ

    env = runtime_env({"project_name": "proj-a"})

    assert env["COMPOSE_PROJECT_NAME"] == "proj-a"
    assert "COMPOSE_PROJECT_NAME" not in os.environ


def test_get_image_id_returns_normalized_id(monkeypatch) -> None:
    """A successful `image inspect` returns the ID with any sha256: prefix stripped."""
    recorded: dict = {}

    def _fake_run(cmd, **kwargs):
        recorded["cmd"] = cmd
        return completed(returncode=0, stdout="sha256:abc123\n")

    scoped(monkeypatch, runtime_helper, "subprocess", run=_fake_run)

    assert get_image_id("podman", "reg/web-terminal:latest") == "abc123"
    assert recorded["cmd"] == [
        "podman",
        "image",
        "inspect",
        "--format",
        "{{.Id}}",
        "reg/web-terminal:latest",
    ]


def test_get_image_id_returns_none_for_missing_image(monkeypatch) -> None:
    """A non-zero exit (no such image) yields None rather than raising."""
    scoped(
        monkeypatch,
        runtime_helper,
        "subprocess",
        run=lambda cmd, **kwargs: completed(returncode=125, stderr="no such image"),
    )
    assert get_image_id("podman", "reg/nope:latest") is None


def test_get_container_image_id_returns_normalized_id(monkeypatch) -> None:
    """A successful `container inspect` returns the created-from image ID, normalized."""
    recorded: dict = {}

    def _fake_run(cmd, **kwargs):
        recorded["cmd"] = cmd
        return completed(returncode=0, stdout="abc123\n")

    scoped(monkeypatch, runtime_helper, "subprocess", run=_fake_run)

    assert get_container_image_id("podman", "als-web-alice") == "abc123"
    assert recorded["cmd"] == [
        "podman",
        "container",
        "inspect",
        "--format",
        "{{.Image}}",
        "als-web-alice",
    ]


def test_get_container_image_id_returns_none_for_missing_container(monkeypatch) -> None:
    """A missing container returns None so the caller can treat it as a no-op."""
    scoped(
        monkeypatch,
        runtime_helper,
        "subprocess",
        run=lambda cmd, **kwargs: completed(returncode=1, stderr="no such container"),
    )
    assert get_container_image_id("podman", "als-web-ghost") is None


def test_inspect_id_returns_none_for_empty_output(monkeypatch) -> None:
    """A zero exit with empty stdout is still treated as absent (None)."""
    scoped(
        monkeypatch,
        runtime_helper,
        "subprocess",
        run=lambda cmd, **kwargs: completed(returncode=0, stdout="\n"),
    )
    assert get_image_id("podman", "reg/web-terminal:latest") is None


@pytest.mark.parametrize(
    "stderr",
    [
        "Error response from daemon: get x: no such volume",
        "Error response from daemon: No such image: x:local",
        "Error: no such container: x",
        "Error: volume x not found",
    ],
)
def test_runtime_reports_absent_on_the_runtimes_own_absence_wording(stderr: str) -> None:
    """A removal that found nothing to remove is classified as absent."""
    assert runtime_reports_absent(stderr)


@pytest.mark.parametrize(
    "stderr",
    [
        "Error response from daemon: remove x: volume is in use - [abc]",
        "",
    ],
)
def test_runtime_reports_absent_is_false_for_a_refusal(stderr: str) -> None:
    """A refusal, and an empty stderr, are failures and never an absence."""
    assert not runtime_reports_absent(stderr)


# --- the shell entry ---------------------------------------------------------

#: A runtime that answers every probe; ``--version`` prints ``$STUB_VERSION`` and
#: ``buildx version`` exits ``$STUB_BUILDX_RC``.
_ANSWERING_RUNTIME = """\
#!/bin/sh
case "$*" in
  --version) printf '%s\\n' "${STUB_VERSION:-Docker version 27.0.0}"; exit 0 ;;
  "buildx version") exit "${STUB_BUILDX_RC:-0}" ;;
esac
exit 0
"""


def _shell_entry(
    tmp_path: Path,
    runtimes: tuple[str, ...],
    *args: str,
    env: dict[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    """Run ``python -m osprey.deployment.runtime_helper`` with only ``runtimes`` on PATH."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(exist_ok=True)
    for name in runtimes:
        stub = bin_dir / name
        stub.write_text(_ANSWERING_RUNTIME)
        stub.chmod(0o755)
    run_env = {
        k: v
        for k, v in os.environ.items()
        if k not in ("CONTAINER_RUNTIME", "DOCKER_BUILDKIT", "PATH")
    }
    run_env["PATH"] = str(bin_dir)
    run_env.update(env or {})
    return subprocess.run(
        [sys.executable, "-m", "osprey.deployment.runtime_helper", *args],
        env=run_env,
        capture_output=True,
        text=True,
        timeout=120,
    )


@pytest.mark.parametrize(
    ("runtimes", "pin", "expected"),
    [
        (("docker", "podman"), None, "docker"),
        (("podman",), None, "podman"),
        (("docker", "podman"), "podman", "podman"),
    ],
    ids=["auto-prefers-docker", "auto-finds-podman", "pinned-podman"],
)
def test_shell_entry_prints_the_runtime_it_decides(
    tmp_path: Path, runtimes: tuple[str, ...], pin: str | None, expected: str
) -> None:
    env = {"CONTAINER_RUNTIME": pin} if pin else {}
    result = _shell_entry(tmp_path, runtimes, env=env)

    assert result.returncode == 0, result.stderr
    assert result.stdout == f"{expected}\n"


def test_shell_entry_refuses_a_pinned_docker_that_is_podman_emulation(tmp_path: Path) -> None:
    result = _shell_entry(
        tmp_path,
        ("docker", "podman"),
        env={"CONTAINER_RUNTIME": "docker", "STUB_VERSION": "podman version 5.0.0"},
    )

    assert result.returncode == 1
    assert result.stdout == ""
    assert " ".join(runtime_helper._PINNED_DOCKER_IS_PODMAN.split()) in " ".join(
        result.stderr.split()
    )


def test_shell_entry_build_refuses_a_docker_without_buildkit(tmp_path: Path) -> None:
    result = _shell_entry(
        tmp_path,
        ("docker",),
        "--build",
        env={"CONTAINER_RUNTIME": "docker", "STUB_BUILDX_RC": "1"},
    )

    assert result.returncode == 1
    assert result.stdout == ""
    assert "docker-buildx-plugin" in result.stderr
    assert "DOCKER_BUILDKIT=1" in result.stderr


def test_shell_entry_build_passes_podman(tmp_path: Path) -> None:
    result = _shell_entry(
        tmp_path,
        ("podman",),
        "--build",
        env={"CONTAINER_RUNTIME": "podman", "STUB_BUILDX_RC": "1"},
    )

    assert result.returncode == 0, result.stderr
    assert result.stdout == "podman\n"


def test_shell_entry_refuses_an_unknown_argument_as_a_usage_error(tmp_path: Path) -> None:
    result = _shell_entry(tmp_path, ("docker",), "--bogus")

    assert result.returncode == 2
    assert result.stdout == ""
    assert "--bogus" in result.stderr


# ---------------------------------------------------------------------------
# runtime_is_rootless: asked of podman only, and only "true" means rootless
# ---------------------------------------------------------------------------


def _rootless_probe(monkeypatch, runtime: str, answer):
    """Resolve *runtime* and answer its info probe with *answer*; return the asked argvs."""
    asked: list[list[str]] = []

    def _answer(argv, **_kwargs):
        asked.append(list(argv))
        if isinstance(answer, BaseException):
            raise answer
        return answer

    runtime_helper.reset_runtime_cache()
    monkeypatch.setattr(runtime_helper, "get_runtime_command", lambda _c=None: [runtime, "compose"])
    monkeypatch.setattr(runtime_helper, "_await_runtime_answer", _answer)
    return asked


def test_rootless_podman_is_reported(monkeypatch: pytest.MonkeyPatch) -> None:
    asked = _rootless_probe(monkeypatch, "podman", completed(0, stdout="true\n"))

    assert runtime_helper.runtime_is_rootless({}) is True
    assert asked == [["podman", "info", "--format", "{{.Host.Security.Rootless}}"]]


def test_rootful_podman_is_not_rootless(monkeypatch: pytest.MonkeyPatch) -> None:
    _rootless_probe(monkeypatch, "podman", completed(0, stdout="false\n"))

    assert runtime_helper.runtime_is_rootless({}) is False


def test_docker_is_never_asked(monkeypatch: pytest.MonkeyPatch) -> None:
    asked = _rootless_probe(monkeypatch, "docker", completed(0, stdout="true\n"))

    assert runtime_helper.runtime_is_rootless({}) is False
    assert asked == []


@pytest.mark.parametrize(
    "answer",
    [
        completed(125, stderr="cannot connect"),
        subprocess.TimeoutExpired(["podman", "info"], 1),
        OSError("no such file"),
    ],
)
def test_a_probe_with_no_answer_reads_as_not_rootless(monkeypatch, answer) -> None:
    _rootless_probe(monkeypatch, "podman", answer)

    assert runtime_helper.runtime_is_rootless({}) is False


def test_no_runtime_reads_as_not_rootless(monkeypatch: pytest.MonkeyPatch) -> None:
    def _none(_config=None):
        raise RuntimeError("no container runtime")

    runtime_helper.reset_runtime_cache()
    monkeypatch.setattr(runtime_helper, "get_runtime_command", _none)

    assert runtime_helper.runtime_is_rootless({}) is False


def test_the_rootless_answer_is_asked_once(monkeypatch: pytest.MonkeyPatch) -> None:
    asked = _rootless_probe(monkeypatch, "podman", completed(0, stdout="true\n"))

    assert runtime_helper.runtime_is_rootless({}) is True
    assert runtime_helper.runtime_is_rootless({}) is True
    assert len(asked) == 1
