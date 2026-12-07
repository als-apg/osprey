"""Where this suite sits in the checkout.

Spelled once, so a test that reads the package source or a file at the
repository root does not count directory levels itself.
"""

from pathlib import Path

#: ``packages/osprey-pyorbit``.
PACKAGE_ROOT = Path(__file__).resolve().parents[3]

#: ``packages/osprey-pyorbit/tests``: the directory a child process needs on
#: ``PYTHONPATH`` to import ``osprey_pyorbit_tests`` and its ``_harness``.
TESTS_ROOT = PACKAGE_ROOT / "tests"

#: The source root a child process needs on ``PYTHONPATH`` to import
#: ``osprey_pyorbit``.
PACKAGE_SRC = PACKAGE_ROOT / "src"

#: The repository checkout the package lives in.
REPO_ROOT = PACKAGE_ROOT.parents[1]
