"""Stamp files for tests, written as literal text.

A test that only needs a valid stamp calls the product writers,
:func:`osprey.upgrade.stamp.write_deployment_stamp` and
:func:`osprey_facility.format_stamp.write_facility_stamp`. A test that needs
exact bytes the writers never produce (a malformed shape, an unknown row, a
row newer than the code) writes them with these helpers; the text is whatever
the test passes.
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


def write_deployment_stamp_text(repo_root: Path, body: str, *, header: bool = True) -> Path:
    """Write the literal deployment stamp of the repository at ``repo_root``.

    ``body`` is the literal YAML after the header, e.g. ``"deployment: 2\\n"``.
    """
    return write_stamp_text(repo_root / DEPLOYMENT_STAMP, (HEADER if header else "") + body)


def write_facility_stamp_text(root: Path, body: str, *, header: bool = True) -> Path:
    """Write the literal facility stamp at the root of the facility tree ``root``.

    ``body`` is the literal YAML after the header, e.g. ``"facility: 2\\n"``.
    """
    return write_stamp_text(root / FORMAT_STAMP_NAME, (HEADER if header else "") + body)
