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

The deployment stamp also records the OSPREY release that last wrote it, under
:data:`_RELEASE_KEY`, as one double-quoted line (``osprey_release:
"2026.12.0"``) a CI pipeline reads with a single ``sed``. It is not a row: it is
read into :attr:`StampRead.release`, never into ``unknown_rows``, and in the
facility stamp it is an unknown row like any other key.

:func:`write_stamp_file` is the one writer. It never lowers a row newer than
the running code knows, keeps every key it does not set, and replaces the file
atomically, or leaves it untouched when the new bytes equal the old.

The stamp is not a ``*.yaml`` source, so the facility build never reads it.
The current format number of the installed package is the largest numbered
entry folder it ships under :data:`FACILITY_ENTRIES`, or 1 when it ships none.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import yaml
from packaging.version import InvalidVersion, Version

from osprey_connectors.safety_file import atomic_replace
from osprey_facility.ledger import format_reached

__all__ = [
    "FACILITY_ENTRIES",
    "FORMAT_STAMP_NAME",
    "StampRead",
    "StampWriteError",
    "current_facility_format",
    "read_facility_stamp",
    "read_stamp_file",
    "write_facility_stamp",
    "write_stamp_file",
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

_RELEASE_KEY = "osprey_release"
"""The deployment stamp's key for the OSPREY release that last wrote it."""

_RELEASE_ROW = "deployment"
"""The one row whose stamp file may record :data:`_RELEASE_KEY`."""

_HEADER = "# Written by OSPREY; never edit by hand.\n"

_NEW_FILE_MODE = 0o644
"""The mode of a stamp file written where none was; an existing file keeps its own."""


@dataclass(frozen=True)
class StampRead:
    """What one stamp file says about one row.

    ``present`` is whether the file exists. ``number`` is the row's value, or
    None when the row is absent (which reads as format 1) or the file is in
    error. ``unknown_rows`` holds every key that is not a known row, with its
    value. ``error`` is a repair sentence naming the file when the file cannot
    be trusted; ``number`` is then None and ``unknown_rows`` empty.
    ``release`` is the OSPREY release the deployment stamp records under
    :data:`_RELEASE_KEY`, or None when it records none or the file is in error.
    """

    present: bool
    number: int | None
    unknown_rows: dict[str, object] = field(default_factory=dict)
    error: str | None = None
    release: str | None = None


class StampWriteError(ValueError):
    """A stamp file that cannot be written; the message is the repair sentence."""


def _release_problem(value: object) -> str | None:
    """Why ``value`` is not a release :data:`_RELEASE_KEY` can record, or None."""
    sentence = f'`{_RELEASE_KEY}` must be an OSPREY release such as "2026.12.0", not {value!r}'
    if not isinstance(value, str) or not value or value != value.strip() or '"' in value:
        return sentence
    try:
        Version(value)
    except InvalidVersion:
        return sentence
    return None


def _error(path: Path, sentence: str) -> StampRead:
    return StampRead(present=True, number=None, unknown_rows={}, error=f"{path}: {sentence}")


_UNREADABLE = (
    yaml.YAMLError,
    ValueError,
    OverflowError,
    LookupError,
    AttributeError,
    RecursionError,
)
"""What PyYAML raises on text it cannot read.

Only its own errors are :class:`yaml.YAMLError`. An impossible date, a tag its
value does not fit, an escape past the last character and nesting past the
recursion limit surface as the plain Python error they ran into. For the escape
that is an ``OverflowError`` before Python 3.13 and a ``ValueError`` since.
"""


def _not_yaml(path: Path, row: str, exc: Exception) -> StampRead:
    """The error for a stamp whose text raised one of :data:`_UNREADABLE`."""
    if isinstance(exc, yaml.YAMLError):
        problem = getattr(exc, "problem", None) or str(exc).splitlines()[0]
    elif isinstance(exc, OverflowError) or str(exc).startswith("chr()"):
        problem = "an escape names a character that does not exist"
    elif isinstance(exc, ValueError):
        problem = str(exc)
    elif isinstance(exc, RecursionError):
        problem = "it nests too deeply"
    else:
        problem = "a value does not fit its tag"
    return _error(path, f"the stamp is not valid YAML ({problem}); write it as `{row}: <number>`")


def read_stamp_file(path: Path, row: str) -> StampRead:
    """Read the stamp file at ``path`` for its own ``row``.

    No file reads as not present. A file without the row's key reads as
    present with no number and no error. An empty file, a document that is not
    a mapping, YAML that does not parse or holds a value that cannot be read
    (an impossible date, a tag its value does not fit), a key that is not a
    string or appears twice, another known row's key, or a value of ``row``
    that is not a positive integer is an error. For the ``deployment`` row, a
    :data:`_RELEASE_KEY` whose value is not a string naming a PEP 440 version
    is an error too; for any other row that key is an unknown row.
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
    except _UNREADABLE as exc:
        return _not_yaml(path, row, exc)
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
    try:
        document = yaml.safe_load(text)
    except _UNREADABLE as exc:
        return _not_yaml(path, row, exc)
    number: int | None = None
    release: str | None = None
    unknown: dict[str, object] = {}
    for key, value in document.items():
        if key == row:
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                return _error(path, f"`{row}` must be a positive whole number, not {value!r}")
            number = value
        elif key in _ROW_FILES:
            return _error(path, f"`{key}` belongs in {_ROW_FILES[key]}; remove it")
        elif key == _RELEASE_KEY and row == _RELEASE_ROW:
            problem = _release_problem(value)
            if problem is not None:
                return _error(
                    path,
                    f"{problem}; remove the line and run osprey upgrade with a released "
                    "osprey-framework to record one",
                )
            release = value
        else:
            unknown[key] = value
    return StampRead(present=True, number=number, unknown_rows=unknown, error=None, release=release)


def _render(row: str, number: int, keys: dict[str, object], release: str | None) -> bytes:
    """The stamp text: the header, then every key in order, ``row`` and the release canonical."""
    lines = [_HEADER]
    for key, value in keys.items():
        if key == row:
            lines.append(f"{row}: {number}\n")
        elif key == _RELEASE_KEY and release is not None:
            lines.append(f'{_RELEASE_KEY}: "{release}"\n')
        else:
            lines.append(yaml.safe_dump({key: value}, default_flow_style=False, sort_keys=False))
    return "".join(lines).encode("utf-8")


def write_stamp_file(
    path: Path, row: str, number: int, *, current: int, release: str | None = None
) -> None:
    """Set ``row`` to ``number`` in the stamp file at ``path``, keeping every other key.

    ``current`` is the newest format of ``row`` the running code knows. The
    write is refused with :class:`StampWriteError` when ``number`` is not a
    positive whole number or exceeds ``current``, when the existing file cannot
    be read (the reader's sentence), when it already holds ``row`` above
    ``current`` (a row newer than the code is never lowered), or when the
    directory holding ``path`` does not exist (it is never created here).

    ``release`` sets :data:`_RELEASE_KEY`, allowed only for the ``deployment``
    row; when it is None, the recorded release is kept as it is. The release is
    always written as the line ``osprey_release: "<release>"``. The file gets
    the header saying OSPREY writes it and is replaced atomically; when the new
    bytes equal the old, the file is not touched at all.
    """
    if row not in _ROW_FILES:
        raise StampWriteError(
            f"{path}: `{row}` is not a stamp row; write one of {sorted(_ROW_FILES)}"
        )
    if release is not None:
        if row != _RELEASE_ROW:
            raise StampWriteError(
                f"{path}: `{_RELEASE_KEY}` is recorded only in {_ROW_FILES[_RELEASE_ROW]}, "
                f"never in the `{row}` stamp"
            )
        problem = _release_problem(release)
        if problem is not None:
            raise StampWriteError(f"{path}: {problem}")
    if isinstance(number, bool) or not isinstance(number, int) or number < 1:
        raise StampWriteError(f"{path}: `{row}` must be a positive whole number, not {number!r}")
    if number > current:
        raise StampWriteError(
            f"{path}: `{row}` format {number} is newer than the {current} this OSPREY knows; "
            "write a format this release ships"
        )
    if not path.parent.is_dir():
        raise StampWriteError(f"{path.parent}: the directory does not exist; create it first")
    read = read_stamp_file(path, row)
    if read.error is not None:
        raise StampWriteError(read.error)
    if read.number is not None and read.number > current:
        raise StampWriteError(
            f"{path}: `{row}` is at format {read.number}, newer than the {current} this OSPREY "
            "knows; upgrade OSPREY, the stamp is never lowered"
        )
    keys: dict[str, object] = {}
    if read.present:
        # The reader validated the document; re-load it for the key order and values.
        keys = dict(yaml.safe_load(path.read_text(encoding="utf-8")))
    keys[row] = number
    kept = release if release is not None else read.release
    if kept is not None:
        keys.setdefault(_RELEASE_KEY, kept)
    data = _render(row, number, keys, kept)
    try:
        if read.present:
            if path.read_bytes() == data:
                return
            mode = path.stat().st_mode & 0o7777
        else:
            mode = _NEW_FILE_MODE
        atomic_replace(path, data, mode=mode)
    except OSError as exc:
        raise StampWriteError(
            f"{path}: the stamp cannot be written ({exc.strerror or exc}); make it writable"
        ) from exc


def write_facility_stamp(root: Path, number: int, *, current: int | None = None) -> None:
    """Set the ``facility`` row of the stamp at the root of the facility tree ``root``.

    ``current`` defaults to :func:`current_facility_format`. A missing facility
    root is refused with :class:`StampWriteError`, never created.
    """
    if not root.is_dir():
        raise StampWriteError(f"{root}: the facility tree does not exist; nothing to stamp")
    write_stamp_file(
        root / FORMAT_STAMP_NAME,
        "facility",
        number,
        current=current_facility_format() if current is None else current,
    )


def read_facility_stamp(root: Path) -> StampRead:
    """Read the ``facility`` row of the stamp at the root of the facility tree ``root``."""
    return read_stamp_file(root / FORMAT_STAMP_NAME, "facility")


def current_facility_format(entries: Path | None = None) -> int:
    """The facility format number the entry folders in ``entries`` reach.

    ``entries`` defaults to :data:`FACILITY_ENTRIES`; the number is
    :func:`~osprey_facility.ledger.format_reached` of that directory.
    """
    return format_reached(FACILITY_ENTRIES if entries is None else entries)
