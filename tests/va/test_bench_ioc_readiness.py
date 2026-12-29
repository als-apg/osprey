"""The bench IOC's readiness poll survives a runtime that answers late."""

from __future__ import annotations

import subprocess

import pytest

from tests.fixtures import bench_ioc


def test_a_log_read_that_times_out_is_not_yet(monkeypatch: pytest.MonkeyPatch) -> None:
    """A slow ``docker logs`` leaves the boot deadline in charge, not a traceback."""

    def slow(*args: str, timeout: float = 0.0) -> subprocess.CompletedProcess:
        raise subprocess.TimeoutExpired(["docker", *args], timeout)

    monkeypatch.setattr(bench_ioc, "docker", slow)

    assert bench_ioc._initialized("some-container") is False
