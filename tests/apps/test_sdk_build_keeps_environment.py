"""An in-process build leaves the caller's environment exactly as it found it.

The SDK harness runs ``osprey build`` without the root ``osprey`` group so a test
process keeps its own environment. That only holds if nothing the build reaches
loads an env chain on its own. Reading a config used to: the build's two config
reads (the compose render and the summary card) applied the chain of the
process's working directory with override, so a test suite run from inside a
deployment repository took that repository's ``.env.shared`` (its proxy
settings included) for the rest of the session.
"""

from __future__ import annotations

import os
from collections.abc import Iterator
from pathlib import Path

import pytest

from osprey.apps.sdk.testing import synthetic_deployment

#: Names nothing reads, so a pass cannot mean "something consumed it first".
SHARED_PROBE = "OSPREY_BUILD_ENV_PROBE_SHARED"
LOCAL_PROBE = "OSPREY_BUILD_ENV_PROBE_LOCAL"


@pytest.fixture
def restored_environ() -> Iterator[None]:
    """Put ``os.environ`` back whole afterwards, so a leak fails one test, not the session."""
    saved = dict(os.environ)
    try:
        yield
    finally:
        os.environ.clear()
        os.environ.update(saved)


@pytest.mark.usefixtures("restored_environ")
def test_an_in_process_build_does_not_load_the_working_directory_env_chain(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for name in (SHARED_PROBE, LOCAL_PROBE):
        monkeypatch.delenv(name, raising=False)
    caller = tmp_path / "caller-repo"
    caller.mkdir()
    (caller / ".env.shared").write_text(
        f"{SHARED_PROBE}=from-shared\nHTTPS_PROXY=http://127.0.0.1:9\n", encoding="utf-8"
    )
    (caller / ".env").write_text(f"{LOCAL_PROBE}=from-local\n", encoding="utf-8")
    monkeypatch.chdir(caller)
    before = dict(os.environ)

    rendered = synthetic_deployment(tmp_path / "deployment", apps={}).build()

    assert rendered is not None
    assert dict(os.environ) == before
