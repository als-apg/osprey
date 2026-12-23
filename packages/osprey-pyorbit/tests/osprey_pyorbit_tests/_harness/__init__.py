"""Framework-free helpers of the ``osprey-pyorbit`` suite.

The checkout paths are re-exported for short imports; :func:`write_deck` writes
a synthetic ``.xdxf`` deck. ``_guards`` holds the autouse guards and the
session hook, and is imported only by the conftest.

Nothing in this package imports ``osprey`` or the framework's ``tests``
package.
"""

from pathlib import Path

from osprey_pyorbit_tests._harness._paths import (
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
    "write_deck",
]


def write_deck(tmp_path: Path, body: str, name: str = "deck.xdxf") -> Path:
    """Write *body* as the content of a synthetic ``.xdxf`` deck under *tmp_path*."""
    deck = tmp_path / name
    deck.write_text(
        f'<?xml version="1.0" encoding="UTF-8"?>\n<xdxf system="synthetic">\n{body}\n</xdxf>\n',
        encoding="utf-8",
    )
    return deck
