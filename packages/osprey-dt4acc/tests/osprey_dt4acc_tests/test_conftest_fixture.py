"""The suite's ``dt4acc_lib`` fixture: skip where the library is absent, fail where required.

Each case runs pytest in a child process on a one-test directory whose conftest
takes the fixture from the suite's own ``tests/conftest.py`` and makes
``dt4acc_lib`` unimportable, so the outcome is the same with and without the
library installed.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

TESTS = Path(__file__).resolve().parents[1]
REQUIRE_LIB = "OSPREY_DT4ACC_REQUIRE_LIB"

_CONFTEST = f"""
import importlib.util
import sys

sys.modules["dt4acc_lib"] = None

_spec = importlib.util.spec_from_file_location("_suite_conftest", {str(TESTS / "conftest.py")!r})
_suite = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_suite)
dt4acc_lib = _suite.dt4acc_lib
"""

_TEST = """
def test_uses_the_library(dt4acc_lib):
    pass
"""


def _run(tmp_path: Path, require: str | None) -> subprocess.CompletedProcess[str]:
    (tmp_path / "pytest.ini").write_text("[pytest]\n")
    (tmp_path / "conftest.py").write_text(_CONFTEST)
    (tmp_path / "test_case.py").write_text(_TEST)
    env = {key: value for key, value in os.environ.items() if key != REQUIRE_LIB}
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(TESTS), env.get("PYTHONPATH")]))
    if require is not None:
        env[REQUIRE_LIB] = require
    return subprocess.run(
        [sys.executable, "-m", "pytest", "-p", "no:cacheprovider", "-rs", "-q", str(tmp_path)],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )


@pytest.mark.parametrize("require", [None, "0", ""])
def test_absent_library_skips(tmp_path: Path, require: str | None) -> None:
    result = _run(tmp_path, require)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "1 skipped" in result.stdout
    assert "uv sync --package osprey-dt4acc --group lib" in result.stdout


def test_absent_library_fails_when_required(tmp_path: Path) -> None:
    result = _run(tmp_path, "1")
    assert result.returncode == 1, result.stdout + result.stderr
    assert "1 error" in result.stdout or "1 failed" in result.stdout
    assert f"{REQUIRE_LIB}=1 and dt4acc_lib does not import" in result.stdout
    assert "skipped" not in result.stdout
