"""Stamp files for tests, written as literal text.

OSPREY ships no stamp writer in this release, so a test that needs a stamp on
disk writes the exact bytes with these helpers. They are not a product writer:
the text is whatever the test passes, malformed shapes included.
"""

from __future__ import annotations

from pathlib import Path

from osprey.upgrade.stamp import DEPLOYMENT_STAMP
from osprey_facility.format_stamp import FORMAT_STAMP_NAME

HEADER = "# Written by OSPREY; never edit by hand.\n"
"""The header comment every stamp file opens with."""


def write_stamp_text(path: Path, text: str) -> Path:
    """Write ``text`` to ``path`` exactly, making its parent directories."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def write_deployment_stamp(repo_root: Path, body: str, *, header: bool = True) -> Path:
    """Write the deployment stamp of the repository at ``repo_root``.

    ``body`` is the literal YAML after the header, e.g. ``"deployment: 2\\n"``.
    """
    return write_stamp_text(repo_root / DEPLOYMENT_STAMP, (HEADER if header else "") + body)


def write_facility_stamp(root: Path, body: str, *, header: bool = True) -> Path:
    """Write the facility stamp at the root of the facility tree ``root``.

    ``body`` is the literal YAML after the header, e.g. ``"facility: 2\\n"``.
    """
    return write_stamp_text(root / FORMAT_STAMP_NAME, (HEADER if header else "") + body)
