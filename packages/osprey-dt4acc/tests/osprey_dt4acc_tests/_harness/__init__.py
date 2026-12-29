"""Framework-free helpers of the ``osprey-dt4acc`` suite.

The checkout paths are re-exported for short imports. ``_guards`` holds the
autouse guards and the session hook, and is imported only by the conftest.

Nothing in this package imports ``osprey`` or the framework's ``tests``
package.
"""

from osprey_dt4acc_tests._harness._paths import (
    PACKAGE_ROOT,
    PACKAGE_SRC,
    REPO_ROOT,
    TESTS_ROOT,
)

__all__ = [
    "PACKAGE_ROOT",
    "PACKAGE_SRC",
    "REPO_ROOT",
    "TESTS_ROOT",
]
