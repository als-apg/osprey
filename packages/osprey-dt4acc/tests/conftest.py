"""Pytest configuration for the ``osprey-dt4acc`` suite.

The guards are framework-free and imported by name from ``_harness._guards``
(see that module for why not as a plugin). The ``dt4acc_lib`` fixture skips a
test that solves with dt4acc-lib where the library is not installed; with
``OSPREY_DT4ACC_REQUIRE_LIB=1`` (the package's own lane, which installs the
``lib`` dependency group) it fails the test instead, so a lane that lost the library
cannot pass by skipping. This file sits above the ``osprey_dt4acc_tests``
package so its session hook loads before collection and so pytest puts this
directory on ``sys.path``.
"""

import importlib
import os

import pytest

from osprey_dt4acc_tests._harness._guards import (  # noqa: F401 - fixtures and hooks, used by name
    pytest_configure,
    restore_cwd,
    restore_environ,
)

#: Set to ``1`` where the library must be installed: its absence fails the test.
REQUIRE_LIB = "OSPREY_DT4ACC_REQUIRE_LIB"


@pytest.fixture
def dt4acc_lib():
    """The ``dt4acc_lib`` module; skips where it is absent, fails if it is required."""
    try:
        return importlib.import_module("dt4acc_lib")
    except ImportError as error:
        if os.environ.get(REQUIRE_LIB) == "1":
            pytest.fail(f"{REQUIRE_LIB}=1 and dt4acc_lib does not import: {error}")
        pytest.skip(
            "dt4acc-lib runs only where it is installed "
            "(uv sync --package osprey-dt4acc --group lib)"
        )
