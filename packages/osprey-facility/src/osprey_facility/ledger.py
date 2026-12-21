"""The ledger entry format: one folder per format break, and its checker.

When a release needs hand-written files rewritten, the rewrite ships as an
**entry folder** in the directory of its row (``facility`` or ``deployment``).
The folder is named ``<format:03d>-<slug>`` and holds ``entry.yml``::

    row: facility              # the row of the directory it sits in
    format: 2                  # the number the row reaches once this entry is done
    kind: guided               # automatic | guided | notice
    warn_from: "2026.10"       # optional; forbidden on a notice
    refuse_from: "2026.12"     # required; on a notice, the release the behaviour changed
    files: ["profile.yml"]     # globs relative to the row's root; required unless notice
    note: One paragraph a facility reads.

Dates are quoted strings ``<year>.<month>`` naming framework releases, compared
as ``(year, month)``. Beside ``entry.yml`` sit the slots its kind needs:
``step.py`` (automatic only), ``guide.md`` (guided only), and
``example/before/`` and ``example/after/`` (automatic and guided), each holding
at least one file. In one directory the formats are unique and run without a
gap from 2.

:func:`load_ledger` checks a whole directory and never raises on content: it
returns the entries that hold and every way the others break, each sentence
naming the entry folder and the rule.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import yaml

__all__ = ["LedgerEntry", "entries_between", "format_reached", "load_ledger"]

_ROWS = ("deployment", "facility")
_KINDS = ("automatic", "guided", "notice")
_ENTRY_FOLDER = re.compile(r"^(\d{3})-(.+)$")
_DATE = re.compile(r"^(\d{4})\.([1-9]|1[0-2])$")
_STRING_TAG = "tag:yaml.org,2002:str"
_ENTRY_FILE = "entry.yml"
_REQUIRED = ("row", "format", "kind", "refuse_from", "note")
_KNOWN = (*_REQUIRED, "warn_from", "files")
_FIRST_FORMAT = 2


@dataclass(frozen=True)
class LedgerEntry:
    """One entry folder that meets the entry format.

    ``slug`` is the folder name after its ``NNN-`` prefix; ``path`` is the
    folder. ``warn_from`` is None when the entry sets none, and ``files`` is
    empty on a notice that names none.
    """

    slug: str
    row: str
    format: int
    kind: str
    warn_from: str | None
    refuse_from: str
    files: tuple[str, ...]
    note: str
    path: Path


def load_ledger(directory: Path, row: str) -> tuple[list[LedgerEntry], list[str]]:
    """Load every entry folder in ``directory``, the ledger of ``row``.

    Returns the entries that meet the entry format, in format order, and every
    error found, each starting with the folder it concerns. A missing directory
    holds no entry. Hidden names are skipped; any other file beside the entry
    folders is an error.
    """
    if row not in _ROWS:
        raise ValueError(f"row must be one of {', '.join(_ROWS)}, not {row!r}")
    if not directory.is_dir():
        return [], []
    entries: list[LedgerEntry] = []
    errors: list[str] = []
    numbered: dict[int, list[Path]] = {}
    for child in sorted(directory.iterdir()):
        if child.name.startswith("."):
            continue
        if not child.is_dir():
            errors.append(f"{child}: only entry folders belong in a ledger directory; move it out")
            continue
        match = _ENTRY_FOLDER.match(child.name)
        if match is None:
            errors.append(
                f"{child}: an entry folder is named `<format:03d>-<slug>`, e.g. `002-{child.name}`"
            )
            continue
        number = int(match.group(1))
        numbered.setdefault(number, []).append(child)
        entry, problems = _check_folder(child, row, number, match.group(2))
        errors.extend(f"{child}: {problem}" for problem in problems)
        if entry is not None and not problems:
            entries.append(entry)
    errors.extend(_check_sequence(directory, numbered))
    entries.sort(key=lambda entry: entry.format)
    return entries, errors


def entries_between(entries: Iterable[LedgerEntry], after: int, upto: int) -> list[LedgerEntry]:
    """The entries that take a row from format ``after`` to ``upto``, in order.

    That is every entry with ``after < format <= upto``.
    """
    return sorted(
        (entry for entry in entries if after < entry.format <= upto),
        key=lambda entry: entry.format,
    )


def format_reached(directory: Path) -> int:
    """The format number the entry folders in ``directory`` reach.

    The largest ``NNN-`` prefix among the folders in ``directory``, or 1 when
    the directory is missing or holds no numbered folder. Folder contents are
    never read, and a missing directory is never created.
    """
    if not directory.is_dir():
        return 1
    numbers = [
        int(match.group(1))
        for child in directory.iterdir()
        if child.is_dir() and (match := _ENTRY_FOLDER.match(child.name))
    ]
    return max(numbers, default=1)


def _check_sequence(directory: Path, numbered: dict[int, list[Path]]) -> list[str]:
    errors: list[str] = []
    for number, folders in sorted(numbered.items()):
        if number < _FIRST_FORMAT:
            errors.extend(
                f"{folder}: formats start at {_FIRST_FORMAT}; format 1 is the row before any entry"
                for folder in folders
            )
        if len(folders) > 1:
            names = ", ".join(f"`{folder.name}`" for folder in folders)
            errors.extend(
                f"{folder}: format {number} is used by {names}; give each entry its own number"
                for folder in folders
            )
    if numbered:
        missing = [n for n in range(_FIRST_FORMAT, max(numbered)) if n not in numbered]
        if missing:
            listed = ", ".join(str(n) for n in missing)
            errors.append(
                f"{directory}: formats run without a gap from {_FIRST_FORMAT}; "
                f"no entry folder has format {listed}"
            )
    return errors


def _check_folder(
    folder: Path, row: str, number: int, slug: str
) -> tuple[LedgerEntry | None, list[str]]:
    document, problems = _read_entry_file(folder / _ENTRY_FILE)
    if document is None:
        return None, problems
    for key in document:
        if key not in _KNOWN:
            problems.append(f"`{key}` is not an entry field; remove it")
    for key in _REQUIRED:
        if key not in document:
            problems.append(f"`{key}` is required; add it to {_ENTRY_FILE}")

    entry_row = document.get("row")
    if "row" in document and entry_row != row:
        problems.append(f"`row` is {entry_row!r} but this is the {row} ledger; write `row: {row}`")

    entry_format = document.get("format")
    if "format" in document:
        if isinstance(entry_format, bool) or not isinstance(entry_format, int):
            problems.append(f"`format` must be a whole number, not {entry_format!r}")
        elif entry_format != number:
            problems.append(
                f"`format` is {entry_format} but the folder prefix is {number:03d}; make them equal"
            )

    kind = document.get("kind")
    if "kind" in document and kind not in _KINDS:
        problems.append(f"`kind` must be one of {', '.join(_KINDS)}, not {kind!r}")
    notice = kind == "notice"

    refuse = _date(document, "refuse_from", problems)
    warn = _date(document, "warn_from", problems)
    if notice and "warn_from" in document:
        problems.append("a notice never refuses, so it takes no `warn_from`; remove it")
    if warn is not None and refuse is not None and refuse < warn:
        problems.append("`refuse_from` comes before `warn_from`; refuse no earlier than you warn")

    files = document.get("files")
    if "files" in document:
        if (
            not isinstance(files, list)
            or not files
            or not all(isinstance(glob, str) and glob for glob in files)
        ):
            problems.append("`files` must be a non-empty list of glob strings")
            files = None
    elif kind in _KINDS and not notice:
        problems.append(
            "`files` is required unless the entry is a notice; list the globs it rewrites"
        )

    note = document.get("note")
    if "note" in document and not (isinstance(note, str) and note.strip()):
        problems.append("`note` must be a paragraph of text")

    if kind in _KINDS:
        problems.extend(_check_slots(folder, kind))

    if problems or not isinstance(kind, str) or not isinstance(note, str):
        return None, problems
    return (
        LedgerEntry(
            slug=slug,
            row=row,
            format=number,
            kind=kind,
            warn_from=document.get("warn_from"),
            refuse_from=document["refuse_from"],
            files=tuple(files or ()),
            note=note.strip(),
            path=folder,
        ),
        [],
    )


def _read_entry_file(path: Path) -> tuple[dict | None, list[str]]:
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return None, [f"every entry folder holds `{_ENTRY_FILE}`; add it"]
    except UnicodeDecodeError:
        return None, [f"`{_ENTRY_FILE}` is not UTF-8 text; save it as UTF-8"]
    except OSError as exc:
        return None, [f"`{_ENTRY_FILE}` cannot be read ({exc.strerror}); make it a readable file"]
    try:
        node = yaml.compose(text, Loader=yaml.SafeLoader)
    except yaml.YAMLError as exc:
        problem = getattr(exc, "problem", None) or str(exc).splitlines()[0]
        return None, [f"`{_ENTRY_FILE}` is not valid YAML ({problem}); fix the syntax"]
    if not isinstance(node, yaml.MappingNode):
        return None, [f"`{_ENTRY_FILE}` must be a mapping of entry fields"]
    seen: set[str] = set()
    for key_node, _ in node.value:
        if not (isinstance(key_node, yaml.ScalarNode) and key_node.tag == _STRING_TAG):
            return None, [f"every key of `{_ENTRY_FILE}` must be a field name"]
        if key_node.value in seen:
            return None, [f"`{key_node.value}` appears twice in `{_ENTRY_FILE}`; keep one"]
        seen.add(key_node.value)
    return yaml.safe_load(text), []


def _date(document: dict, key: str, problems: list[str]) -> tuple[int, int] | None:
    if key not in document:
        return None
    value = document[key]
    if not isinstance(value, str):
        problems.append(
            f'`{key}` must be a quoted date such as "2026.10", not {value!r}; quote the date'
        )
        return None
    match = _DATE.match(value)
    if match is None:
        problems.append(
            f'`{key}` must be a release `<year>.<month>` such as "2026.10", not {value!r}'
        )
        return None
    return int(match.group(1)), int(match.group(2))


def _check_slots(folder: Path, kind: str) -> list[str]:
    problems: list[str] = []
    for slot, owner, article in (("step.py", "automatic", "an"), ("guide.md", "guided", "a")):
        present = (folder / slot).exists()
        if kind == owner and not present:
            problems.append(f"the entry is {kind}, so it holds `{slot}`; add it")
        elif kind != owner and present:
            problems.append(f"`{slot}` belongs only to {article} {owner} entry; remove it")
    if kind == "notice":
        if (folder / "example").exists():
            problems.append("a notice holds no `example/`; remove it")
        return problems
    problems.extend(
        f"the entry is {kind}, so `example/{side}/` holds at least one file "
        f"showing the tree {side} the entry; add it"
        for side in ("before", "after")
        if not _holds_a_file(folder / "example" / side)
    )
    return problems


def _holds_a_file(directory: Path) -> bool:
    """Whether ``directory`` holds a file that is not hidden, at any depth."""
    if not directory.is_dir():
        return False
    return any(
        path.is_file()
        and not any(part.startswith(".") for part in path.relative_to(directory).parts)
        for path in directory.rglob("*")
    )
