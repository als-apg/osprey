"""The harness image build runs again after a dropped package index connection, and only then."""

from __future__ import annotations

import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from tests.deployment.web_terminals import _harness_image as harness

DROPPED = (
    "#6 1.414 ERROR: Could not install packages due to an OSError: "
    "(\"Connection broken: BrokenPipeError(32, 'Broken pipe')\", BrokenPipeError(32, 'Broken pipe'))"
)
NO_SUCH_VERSION = "#6 1.2 ERROR: No matching distribution found for fastapi>=999"


def _docker(monkeypatch: pytest.MonkeyPatch, failures: list[str]) -> list[list[str]]:
    """Stand in for docker: no image present, one failed build per entry of *failures*."""
    builds: list[list[str]] = []
    left = list(failures)

    def run(cmd: list[str], **_kwargs: object) -> subprocess.CompletedProcess[str]:
        if cmd[1] == "image":
            return subprocess.CompletedProcess(cmd, 1, "", "")
        builds.append(cmd)
        if left:
            return subprocess.CompletedProcess(cmd, 1, "", left.pop(0))
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(harness, "subprocess", SimpleNamespace(run=run))
    monkeypatch.setattr(harness, "time", SimpleNamespace(sleep=lambda _seconds: None))
    return builds


def test_a_dropped_index_connection_builds_again(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    builds = _docker(monkeypatch, [DROPPED])
    assert harness.build_harness_image(tmp_path).startswith(harness.HARNESS_REPOSITORY)
    assert len(builds) == 2


def test_an_index_that_keeps_dropping_fails_the_build(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    attempts = len(harness.BUILD_RETRY_DELAYS_S) + 1
    builds = _docker(monkeypatch, [DROPPED] * (attempts + 1))
    with pytest.raises(AssertionError, match="Connection broken"):
        harness.build_harness_image(tmp_path)
    assert len(builds) == attempts


def test_any_other_build_failure_is_final(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    builds = _docker(monkeypatch, [NO_SUCH_VERSION])
    with pytest.raises(AssertionError, match="No matching distribution"):
        harness.build_harness_image(tmp_path)
    assert len(builds) == 1
