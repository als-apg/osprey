"""Pytest configuration for the ``osprey-pyorbit`` suite.

The guards are framework-free and imported by name from ``_harness._guards``
(see that module for why not as a plugin). The ``orbit`` fixture skips a test
that tracks with PyORBIT3 where PyORBIT3 is not installed. This file sits above the
``osprey_pyorbit_tests`` package so its session hook loads before collection
and so pytest puts this directory on ``sys.path``.
"""

import pytest

from osprey_pyorbit_tests._harness._guards import (  # noqa: F401 - fixtures and hooks, used by name
    pytest_configure,
    restore_cwd,
    restore_environ,
)


@pytest.fixture
def orbit():
    return pytest.importorskip(
        "orbit", reason="PyORBIT3 runs only in the package test image (tests/image/run.sh)"
    )
