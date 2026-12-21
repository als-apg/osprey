"""The format stamp: which format number a tree of hand-written files is at.

OSPREY numbers the shapes of the files a facility writes by hand. When a
release needs those files rewritten, the number rises by one and the rewrite
ships as an entry folder; the number a tree has reached is kept in a **stamp
file** beside the files it numbers. The stamps form one table stored in two
places, one row per file:

- ``facility`` — :data:`FORMAT_STAMP_NAME` at the root of the facility tree
  (the machine root), owned by this module;
- ``deployment`` — ``.osprey/format`` in the deployment repository, owned by
  the framework, which reads it with :func:`read_stamp_file` as well.

A stamp file is a YAML mapping of ``<row>: <int>`` under a header comment
saying OSPREY writes it. :func:`read_stamp_file` never raises on content: what
it finds is returned as a :class:`StampRead`, with any problem stated as a
repair sentence in ``error``. Keys it does not know are rows of a newer
release and are handed back in ``unknown_rows`` for the caller to report.

The stamp is not a ``*.yaml`` source, so the facility build never reads it.
The current format number of the installed package is the largest numbered
entry folder it ships under :data:`FACILITY_ENTRIES`, or 1 when it ships none.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import yaml

from osprey_facility.ledger import format_reached

__all__ = [
    "FACILITY_ENTRIES",
    "FORMAT_STAMP_NAME",
    "StampRead",
    "current_facility_format",
    "read_facility_stamp",
    "read_stamp_file",
]

FORMAT_STAMP_NAME = ".osprey-format"
"""The facility stamp's file name, at the root of the facility tree."""

FACILITY_ENTRIES: Path = Path(__file__).parent / "entries"
"""The directory of facility entry folders this package ships.

Each entry folder is named ``<format:03d>-<slug>``. The directory may be
absent, which means the package ships no entry and the facility format is 1.
"""

_ROW_FILES: dict[str, str] = {
    "deployment": ".osprey/format",
    "facility": FORMAT_STAMP_NAME,
}
"""Every known row and the file it belongs in."""

_STRING_TAG = "tag:yaml.org,2002:str"


@dataclass(frozen=True)
class StampRead:
    """What one stamp file says about one row.

    ``present`` is whether the file exists. ``number`` is the row's value, or
    None when the row is absent (which reads as format 1) or the file is in
    error. ``unknown_rows`` holds every key that is not a known row, with its
    value. ``error`` is a repair sentence naming the file when the file cannot
    be trusted; ``number`` is then None and ``unknown_rows`` empty.
    """

    present: bool
    number: int | None
    unknown_rows: dict[str, object] = field(default_factory=dict)
    error: str | None = None


def _error(path: Path, sentence: str) -> StampRead:
    return StampRead(present=True, number=None, unknown_rows={}, error=f"{path}: {sentence}")


def read_stamp_file(path: Path, row: str) -> StampRead:
    """Read the stamp file at ``path`` for its own ``row``.

    No file reads as not present. A file without the row's key reads as
    present with no number and no error. An empty file, a document that is not
    a mapping, YAML that does not parse, a key that is not a string or appears
    twice, another known row's key, or a value of ``row`` that is not a
    positive integer is an error.
    """
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return StampRead(present=False, number=None, unknown_rows={}, error=None)
    except UnicodeDecodeError:
        return _error(path, "the stamp is not UTF-8 text; delete it and let OSPREY write it again")
    except OSError as exc:
        return _error(path, f"the stamp cannot be read ({exc.strerror}); make it a readable file")
    try:
        node = yaml.compose(text, Loader=yaml.SafeLoader)
    except yaml.YAMLError as exc:
        problem = getattr(exc, "problem", None) or str(exc).splitlines()[0]
        return _error(
            path, f"the stamp is not valid YAML ({problem}); write it as `{row}: <number>`"
        )
    if node is None:
        return _error(path, f"the stamp is empty; write it as `{row}: <number>`")
    if not isinstance(node, yaml.MappingNode):
        return _error(path, f"the stamp is not a mapping; write it as `{row}: <number>`")
    seen: set[str] = set()
    for key_node, _ in node.value:
        if not (isinstance(key_node, yaml.ScalarNode) and key_node.tag == _STRING_TAG):
            return _error(path, "every key of the stamp must be a row name; remove the other keys")
        if key_node.value in seen:
            return _error(path, f"`{key_node.value}` appears twice; keep one")
        seen.add(key_node.value)
    document = yaml.safe_load(text)
    number: int | None = None
    unknown: dict[str, object] = {}
    for key, value in document.items():
        if key == row:
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                return _error(path, f"`{row}` must be a positive whole number, not {value!r}")
            number = value
        elif key in _ROW_FILES:
            return _error(path, f"`{key}` belongs in {_ROW_FILES[key]}; remove it")
        else:
            unknown[key] = value
    return StampRead(present=True, number=number, unknown_rows=unknown, error=None)


def read_facility_stamp(root: Path) -> StampRead:
    """Read the ``facility`` row of the stamp at the root of the facility tree ``root``."""
    return read_stamp_file(root / FORMAT_STAMP_NAME, "facility")


def current_facility_format(entries: Path | None = None) -> int:
    """The facility format number the entry folders in ``entries`` reach.

    ``entries`` defaults to :data:`FACILITY_ENTRIES`; the number is
    :func:`~osprey_facility.ledger.format_reached` of that directory.
    """
    return format_reached(FACILITY_ENTRIES if entries is None else entries)
