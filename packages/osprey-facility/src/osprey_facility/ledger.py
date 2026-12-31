"""The ledger entry format: one folder per format break, and its checker.

When a release needs hand-written files rewritten, the rewrite ships as an
**entry folder** in the directory of its row (``facility`` or ``deployment``).
The folder is named ``<format:03d>-<slug>`` and holds ``entry.yml``::

    row: facility              # the row of the directory it sits in
    format: 2                  # the number the row reaches once this entry is done
    kind: guided               # automatic | guided | notice
    title: Files move          # what changes, in a few words; not on a guided entry
    warn_from: "2026.10"       # optional; forbidden on a notice
    refuse_from: "2026.12"     # required; on a notice, the release the behaviour changed
    files: ["profile.yml"]     # globs relative to the row's root; required unless notice
    note: One paragraph a facility reads.

A guided entry has its title in its ``guide.md``, whose first line is ``# <title>``.

Dates are quoted strings ``<year>.<month>`` naming framework releases, compared
as ``(year, month)``. Beside ``entry.yml`` sit the slots its kind needs:
``step.py`` (automatic only), ``guide.md`` and ``check.py`` (guided only),
and ``example/`` (automatic and guided). In one directory the formats are
unique and run without a gap from 2.

``example/`` holds one case as ``example/before/`` and ``example/after/``, or
one folder per case, ``example/<case>/``. An automatic case holds ``before/``
and ``after/``; a guided case holds ``before/`` and ``remaining.yml``, the
list of sentences ``remaining`` gives on it (``[]`` when nothing is left).
Each ``before/`` and ``after/`` holds at least one file that is not hidden.

``step.py`` defines ``plan(root: Path) -> dict[str, bytes | str | None]``:
keys are POSIX paths relative to the row's root; a value is the new bytes of
the file, ``None`` to delete it, or a ``str`` naming the relative path the key
moves from (a file, a link or a whole directory); an empty dict means no work.
:func:`check_plan` holds a plan to its rules and :func:`apply_plan` applies a
checked one, and its :class:`PlanUndo` puts the tree back on request and names
what it could not; both the upgrade and :func:`verify_examples` run plans
through them. ``check.py`` defines
``remaining(root: Path) -> list[str]``, one sentence per thing left to do by
hand, empty when done. Neither ever writes. Each file is self-contained: it
never imports ``osprey`` or an ``osprey_*`` package, and imports only the
standard library and ``yaml`` (a deployment entry may also import
``ruamel.yaml``), never relatively.

:func:`load_ledger` checks a whole directory and never raises on content: it
returns the entries that hold and every way the others break, each sentence
naming the entry folder and the rule. It reads entry code only as a syntax tree
(the import rule and the required function) and never executes it.
:func:`load_entry_function` is the one loader of entry code: it runs one
entry file and hands back the function it defines, for whatever runs entry
code. :func:`verify_examples` runs an entry's code against its examples, for
the ledger check and the ledger tests.
"""

from __future__ import annotations

import ast
import os
import re
import shutil
import stat
import sys
import tempfile
import time
import types
import uuid
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import cast

import yaml

from osprey_connectors.safety_file import atomic_replace

__all__ = [
    "CheckedPlan",
    "EntryCodeUnloadable",
    "LedgerEntry",
    "PlanApplyFailed",
    "PlanRefused",
    "PlanUndo",
    "apply_plan",
    "check_plan",
    "entries_between",
    "format_reached",
    "load_entry_function",
    "load_ledger",
    "undo_outcome",
    "verify_examples",
]

_ROWS = ("deployment", "facility")
_KINDS = ("automatic", "guided", "notice")
_ENTRY_FOLDER = re.compile(r"^(\d{3})-(.+)$")
_DATE = re.compile(r"^(\d{4})\.([1-9]|1[0-2])$")
_STRING_TAG = "tag:yaml.org,2002:str"
_ENTRY_FILE = "entry.yml"
_REQUIRED = ("row", "format", "kind", "refuse_from", "note")
_KNOWN = (*_REQUIRED, "title", "warn_from", "files")
_TITLE_LENGTH = 72
_FIRST_FORMAT = 2
_STEP = "step.py"
_CHECK = "check.py"
_GUIDE = "guide.md"
_REMAINING_FILE = "remaining.yml"
# The format stamps a tree comparison leaves out: the facility and the deployment one.
_STAMP_FILES = (".osprey-format", ".osprey/format")
_REQUIRED_FUNCTION = {_STEP: "plan", _CHECK: "remaining"}
# Beyond the standard library, what an entry of each row may import: the
# dependency set of the package that runs it.
_ALLOWED_IMPORTS = {
    "facility": ("yaml",),
    "deployment": ("yaml", "ruamel.yaml"),
}


@dataclass(frozen=True)
class LedgerEntry:
    """One entry folder that meets the entry format.

    ``slug`` is the folder name after its ``NNN-`` prefix; ``path`` is the
    folder. ``title`` says in a few words what changes, or what a guided entry
    asks for. ``warn_from`` is None when the entry sets none, and ``files`` is
    empty on a notice that names none.
    """

    slug: str
    row: str
    format: int
    kind: str
    warn_from: str | None
    refuse_from: str
    files: tuple[str, ...]
    title: str
    note: str
    path: Path


def load_ledger(directory: Path, row: str) -> tuple[list[LedgerEntry], list[str]]:
    """Load every entry folder in ``directory``, the ledger of ``row``.

    Returns the entries that meet the entry format, in format order, and every
    error found, each starting with the folder it concerns. A missing directory
    holds no entry. Hidden names are skipped; any other file beside the entry
    folders is an error.

    The answer is kept for the process and read again when anything below
    ``directory`` has changed.
    """
    if row not in _ROWS:
        raise ValueError(f"row must be one of {', '.join(_ROWS)}, not {row!r}")
    if not directory.is_dir():
        return [], []
    key = (str(directory), row)
    state = _directory_state(directory)
    held = _LOADED.get(key)
    if state is not None and held is not None and held[0] == state:
        return list(held[1]), list(held[2])
    entries, errors = _load_ledger(directory, row)
    if state is not None:
        _LOADED[key] = (state, entries, errors)
    return list(entries), list(errors)


_State = tuple[tuple[str, int, int, int, int, int], ...]

_LOADED: dict[tuple[str, str], tuple[_State, list[LedgerEntry], list[str]]] = {}
"""What :func:`load_ledger` answered per directory and row, with the state it answered for."""

_SETTLED_NS = 2_000_000_000
"""How long ago the newest change below a directory must lie for its state to tell changes apart."""


def _directory_state(directory: Path) -> _State | None:
    """The name, mode, size, inode and both change times of everything below ``directory``.

    None when something below it changed within the last two seconds: a file
    rewritten at the same size inside one tick of the filesystem clock keeps its
    modification time, so so young a state cannot say that nothing changed. None
    also when a link is below it, whose target this does not look at.
    """
    found: list[tuple[str, int, int, int, int, int]] = []
    newest = 0
    for dirpath, dirnames, filenames in os.walk(directory, followlinks=False):
        dirnames.sort()
        for name in [dirpath, *(os.path.join(dirpath, name) for name in sorted(filenames))]:
            held = os.lstat(name)
            if stat.S_ISLNK(held.st_mode):
                return None
            newest = max(newest, held.st_mtime_ns, held.st_ctime_ns)
            found.append(
                (name, held.st_mode, held.st_size, held.st_ino, held.st_mtime_ns, held.st_ctime_ns)
            )
        if any(os.path.islink(os.path.join(dirpath, name)) for name in dirnames):
            return None
    if time.time_ns() - newest < _SETTLED_NS:
        return None
    return tuple(found)


def _load_ledger(directory: Path, row: str) -> tuple[list[LedgerEntry], list[str]]:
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

    title = _title(folder, document, kind, problems)

    if kind in _KINDS:
        problems.extend(_check_slots(folder, kind))
        problems.extend(_check_code(folder, kind, row))

    if problems or not isinstance(kind, str) or not isinstance(note, str) or title is None:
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
            title=title,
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


def _title(
    folder: Path, document: dict[str, object], kind: object, problems: list[str]
) -> str | None:
    """The entry's title: its ``title``, or the first line of a guided entry's guide."""
    if kind == "guided":
        if "title" in document:
            problems.append(
                f"the title of a guided entry is the first line of {_GUIDE}; remove `title`"
            )
        try:
            first = (folder / _GUIDE).read_text(encoding="utf-8").partition("\n")[0]
        except (OSError, UnicodeDecodeError):
            return None  # the slots say what is missing
        if not first.startswith("# ") or not first[2:].strip():
            problems.append(f"{_GUIDE} starts with its title, `# <title>`; write one")
            return None
        return first[2:].strip()
    if kind not in _KINDS:
        return None  # which file holds the title follows from the kind
    if "title" not in document:
        problems.append(f"`title` is required; add it to {_ENTRY_FILE}")
        return None
    title = document["title"]
    if not isinstance(title, str) or not title.strip() or "\n" in title.strip():
        problems.append("`title` must be one line of text")
        return None
    title = title.strip()
    if len(title) > _TITLE_LENGTH or title.endswith("."):
        problems.append(f"`title` must be at most {_TITLE_LENGTH} characters, with no full stop")
        return None
    return title


def _check_slots(folder: Path, kind: str) -> list[str]:
    problems: list[str] = []
    for slot, owner, article in (
        (_STEP, "automatic", "an"),
        (_GUIDE, "guided", "a"),
        (_CHECK, "guided", "a"),
    ):
        present = (folder / slot).exists()
        if kind == owner and not present:
            problems.append(f"the entry is {kind}, so it holds `{slot}`; add it")
        elif kind != owner and present:
            problems.append(f"`{slot}` belongs only to {article} {owner} entry; remove it")
    if kind == "notice":
        if (folder / "example").exists():
            problems.append("a notice holds no `example/`; remove it")
        return problems
    problems.extend(_check_examples(folder / "example", kind))
    return problems


def _check_examples(example: Path, kind: str) -> list[str]:
    """The example layout of an automatic or guided entry: one pair, or one folder per case."""
    cases = _cases(example)
    if cases is None:
        return [
            "`example/` holds either `before/` and `after/`, or one folder per case; "
            "move the pair into a case folder"
        ]
    if not cases:
        cases = [("example", example)]
    single = cases[0][1] == example
    problems: list[str] = []
    for label, case in cases:
        wanted = ("before", "after") if single or kind == "automatic" else ("before",)
        problems.extend(
            f"the entry is {kind}, so `{label}/{side}/` holds at least one file "
            f"showing the tree {side} the entry; add it"
            for side in wanted
            if not _holds_a_file(case / side)
        )
        if single:
            continue
        expected = {*wanted} if kind == "automatic" else {"before", _REMAINING_FILE}
        problems.extend(
            f"`{label}/{child.name}` is not part of a {kind} case, which holds "
            f"{' and '.join(f'`{name}`' for name in sorted(expected))}; remove it"
            for child in sorted(case.iterdir())
            if not child.name.startswith(".") and child.name not in expected
        )
        if kind == "guided":
            _expected, problem = _expected_remaining(case, label)
            if problem is not None:
                problems.append(problem)
    return problems


def _cases(example: Path) -> list[tuple[str, Path]] | None:
    """Each example case as ``(label, folder)``; ``[]`` for the one-pair layout, None when mixed.

    The one-pair layout holds ``before/`` or ``after/`` directly; otherwise
    every folder that is not hidden is a case.
    """
    if not example.is_dir():
        return []
    children = [child for child in sorted(example.iterdir()) if not child.name.startswith(".")]
    pair = {"before", "after"}
    if any(child.name in pair for child in children):
        if any(child.name not in pair for child in children):
            return None
        return []
    return [(f"example/{child.name}", child) for child in children if child.is_dir()]


def _expected_remaining(case: Path, label: str) -> tuple[list[str], str | None]:
    """The sentences a guided case's ``remaining.yml`` lists, or the problem with the file."""
    path = case / _REMAINING_FILE
    shape = (
        f"`{label}/{_REMAINING_FILE}` is the YAML list of sentences `remaining` gives "
        f"on `{label}/before/`, `[]` when nothing is left"
    )
    try:
        document = yaml.safe_load(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return [], f"{shape}; add it"
    except (OSError, UnicodeDecodeError, yaml.YAMLError):
        return [], f"{shape}; fix it"
    if not (isinstance(document, list) and all(isinstance(item, str) for item in document)):
        return [], f"{shape}; fix it"
    return document, None


def _check_code(folder: Path, kind: str, row: str) -> list[str]:
    """The import rule and the required function of the code slots ``kind`` owns."""
    slots = {"automatic": (_STEP,), "guided": (_CHECK,)}.get(kind, ())
    problems: list[str] = []
    for slot in slots:
        path = folder / slot
        if path.is_file():
            problems.extend(_check_source(path, row))
    return problems


def _check_source(path: Path, row: str) -> list[str]:
    slot = path.name
    try:
        source = path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        return [f"`{slot}` is not UTF-8 text; save it as UTF-8"]
    except OSError as exc:
        return [f"`{slot}` cannot be read ({exc.strerror}); make it a readable file"]
    try:
        tree = ast.parse(source, filename=str(path))
    except SyntaxError as exc:
        return [f"`{slot}` is not valid Python ({exc.msg}, line {exc.lineno}); fix the syntax"]
    problems = [problem for node in ast.walk(tree) for problem in _check_import(node, slot, row)]
    function = _REQUIRED_FUNCTION[slot]
    if not any(isinstance(node, ast.FunctionDef) and node.name == function for node in tree.body):
        problems.append(f"`{slot}` defines no top-level `{function}(root)`; add it")
    return problems


def _check_import(node: ast.AST, slot: str, row: str) -> list[str]:
    if isinstance(node, ast.Import):
        modules = [[alias.name] for alias in node.names]
    elif isinstance(node, ast.ImportFrom):
        if node.level:
            return [
                f"`{slot}` uses a relative import; an entry is one self-contained file, "
                "so import only the standard library and its row's libraries"
            ]
        module = node.module or ""
        # `from a import b` may name a module `a.b` as well as an attribute of `a`.
        modules = [[module, f"{module}.{alias.name}"] for alias in node.names]
    else:
        return []
    problems: list[str] = []
    for candidates in modules:
        if any(_allowed(name, row) for name in candidates):
            continue
        name = candidates[0]
        top = name.partition(".")[0]
        if top == "osprey" or top.startswith("osprey_"):
            problems.append(
                f"`{slot}` imports `{name}`; an entry never imports `osprey` or an "
                "`osprey_*` package, so copy what it needs into the file"
            )
        else:
            libraries = " and ".join(f"`{library}`" for library in _ALLOWED_IMPORTS[row])
            problems.append(
                f"`{slot}` imports `{name}`; a {row} entry imports only the standard "
                f"library and {libraries}; remove the import"
            )
    return problems


def _allowed(name: str, row: str) -> bool:
    if name.partition(".")[0] in sys.stdlib_module_names:
        return True
    return any(
        name == library or name.startswith(f"{library}.") for library in _ALLOWED_IMPORTS[row]
    )


def _holds_a_file(directory: Path) -> bool:
    """Whether ``directory`` holds a file that is not hidden, at any depth."""
    if not directory.is_dir():
        return False
    return any(
        path.is_file()
        and not any(part.startswith(".") for part in path.relative_to(directory).parts)
        for path in directory.rglob("*")
    )


def verify_examples(entry: LedgerEntry) -> list[str]:
    """Run ``entry``'s code on each example case; every way it misses them, as errors.

    Automatic: ``plan(before)``, checked and applied by :func:`check_plan` and
    :func:`apply_plan` to a copy of ``before``, gives ``after``, and
    ``plan(after)`` is ``{}``. Guided: in the one-pair layout
    ``remaining(before)`` lists something and ``remaining(after)`` is empty;
    in a case folder ``remaining(before)`` is the list ``remaining.yml``
    holds. Trees compare file bytes, link targets and the set of directories,
    empty ones included; hidden files count, except ``.git`` and the format
    stamps. A notice has nothing to run. The code always runs on temporary
    copies, so the examples are never touched, and a plan the copy cannot
    take is reported, never raised. Each error starts with the entry folder.
    Call it on an entry :func:`load_ledger` returned: unlike loading, this
    executes entry code.
    """
    if entry.kind == "automatic":
        problems = _verify_step(entry.path)
    elif entry.kind == "guided":
        problems = _verify_check(entry.path)
    else:
        problems = []
    return [f"{entry.path}: {problem}" for problem in problems]


def _example_cases(folder: Path) -> tuple[bool, list[tuple[str, Path]]]:
    """Whether the entry uses the one-pair layout, and its cases as ``(label, folder)``."""
    example = folder / "example"
    cases = _cases(example) or []
    return (not cases, cases or [("example", example)])


def _verify_step(folder: Path) -> list[str]:
    try:
        plan = load_entry_function(folder / _STEP, "plan")
    except EntryCodeUnloadable as exc:
        return [f"{exc}; {exc.remedy}"]
    problems: list[str] = []
    _single, cases = _example_cases(folder)
    with tempfile.TemporaryDirectory() as scratch:
        for index, (label, case) in enumerate(cases):
            here = Path(scratch) / str(index)
            before = _copy_example(case / "before", here / "before")
            problem = _run_plan(plan, before, f"{label}/before")
            if problem is None:
                differences = _differences(_tree(before), _tree(case / "after"))
                if differences:
                    problem = (
                        f"`plan({label}/before)` applied to `{label}/before/` does not give "
                        f"`{label}/after/`: {'; '.join(differences)}; make the step and the "
                        "example agree"
                    )
            if problem is not None:
                problems.append(problem)
            after = _copy_example(case / "after", here / "after")
            changes, problem = _call(plan, after, "plan", f"{label}/after")
            if problem is None and changes != {}:
                listed = (
                    ", ".join(f"`{key}`" for key in sorted(map(str, changes)))
                    if isinstance(changes, dict)
                    else repr(changes)
                )
                problem = (
                    f"`plan({label}/after)` returns {listed}, not `{{}}`; a step finds no "
                    "work on a tree it already rewrote"
                )
            if problem is not None:
                problems.append(problem)
    return problems


def _run_plan(plan: Callable[[Path], object], root: Path, side: str) -> str | None:
    """Apply ``plan(root)`` to ``root``; the problem when it cannot be applied."""
    changes, problem = _call(plan, root, "plan", side)
    if problem is not None:
        return problem
    if not isinstance(changes, dict):
        return (
            f"`plan` returns {type(changes).__name__}, not a dict of paths to bytes, "
            "None or the path a file moves from"
        )
    try:
        apply_plan(check_plan(changes, root))
    except PlanRefused as refused:
        return f"`plan` {refused}; fix the step"
    except PlanApplyFailed as failed:
        return f"`plan({side})` cannot be applied to `{side}/`: {failed}; fix the step"
    return None


def _verify_check(folder: Path) -> list[str]:
    try:
        remaining = load_entry_function(folder / _CHECK, "remaining")
    except EntryCodeUnloadable as exc:
        return [f"{exc}; {exc.remedy}"]
    problems: list[str] = []
    single, cases = _example_cases(folder)
    with tempfile.TemporaryDirectory() as scratch:
        for index, (label, case) in enumerate(cases):
            sides = ("before", "after") if single else ("before",)
            for side in sides:
                root = _copy_example(case / side, Path(scratch) / str(index) / side)
                left, problem = _call(remaining, root, "remaining", f"{label}/{side}")
                if problem is None:
                    problem = (
                        _judge_remaining(left, side) if single else _judge_case(left, case, label)
                    )
                if problem is not None:
                    problems.append(problem)
    return problems


def _judge_remaining(left: object, side: str) -> str | None:
    if not _sentences(left):
        return f"`remaining(example/{side})` returns {left!r}, not a list of sentences"
    if side == "before" and not left:
        return (
            "`remaining(example/before)` is empty; on the tree before the entry "
            "the check lists what is left to do"
        )
    if side == "after" and left:
        return (
            f"`remaining(example/after)` lists {left!r}; on the tree after the "
            "entry the check finds nothing left"
        )
    return None


def _judge_case(left: object, case: Path, label: str) -> str | None:
    if not _sentences(left):
        return f"`remaining({label}/before)` returns {left!r}, not a list of sentences"
    expected, problem = _expected_remaining(case, label)
    if problem is not None:
        return problem
    if left != expected:
        return (
            f"`remaining({label}/before)` lists {left!r}, but `{label}/{_REMAINING_FILE}` "
            f"holds {expected!r}; make the check and the example agree"
        )
    return None


def _sentences(left: object) -> bool:
    return isinstance(left, list) and all(isinstance(item, str) for item in left)


class EntryCodeUnloadable(Exception):
    """An entry file could not be run, or defines no such function.

    The message is one sentence naming the file; ``remedy`` is the short
    instruction that fixes it (``fix it`` or ``add it``), for a caller that
    tells the entry's author what to do.
    """

    def __init__(self, sentence: str, remedy: str) -> None:
        super().__init__(sentence)
        self.remedy = remedy


def load_entry_function(path: Path, name: str) -> Callable[[Path], object]:
    """The function ``name`` defined by the entry file at ``path``.

    The file runs as a module under a name no import can see afterwards.
    Raises :class:`EntryCodeUnloadable` when the file cannot be read or run,
    or defines no callable ``name``.
    """
    module_name = f"_osprey_ledger_entry_{uuid.uuid4().hex}"
    module = types.ModuleType(module_name)
    module.__file__ = str(path)
    sys.modules[module_name] = module
    try:
        exec(compile(path.read_bytes(), str(path), "exec"), module.__dict__)
    except Exception as exc:  # entry code may fail any way; report it
        raise EntryCodeUnloadable(
            f"`{path.name}` fails to load ({type(exc).__name__}: {exc})", "fix it"
        ) from exc
    finally:
        sys.modules.pop(module_name, None)
    function = getattr(module, name, None)
    if not callable(function):
        raise EntryCodeUnloadable(f"`{path.name}` defines no `{name}(root)`", "add it")
    return cast(Callable[[Path], object], function)


def _call(
    function: Callable[[Path], object], root: Path, name: str, side: str
) -> tuple[object, str | None]:
    try:
        return function(root), None
    except Exception as exc:  # entry code may fail any way; report it
        return None, f"`{name}({side})` raises {type(exc).__name__}: {exc}; fix it"


def _copy_example(source: Path, target: Path) -> Path:
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(source, target, symlinks=True)
    return target


_Node = tuple[str, bytes | str | None]


def _tree(directory: Path) -> dict[str, _Node]:
    """Every directory, file and link under ``directory``, by POSIX path.

    A directory is keyed with a trailing ``/``; a file carries its bytes and
    a link its target. ``.git`` and the format stamps are not part of a tree.
    """
    found: dict[str, _Node] = {}
    for dirpath, dirnames, filenames in os.walk(directory, followlinks=False):
        here = Path(dirpath)
        dirnames[:] = sorted(name for name in dirnames if name != ".git")
        for name in [*dirnames, *filenames]:
            path = here / name
            key = path.relative_to(directory).as_posix()
            if name == ".git" or key in _STAMP_FILES:
                continue
            if path.is_symlink():
                found[key] = ("link", os.readlink(path))
            elif name in dirnames:
                found[f"{key}/"] = ("directory", None)
            else:
                found[key] = ("file", path.read_bytes())
    return found


def _differences(got: dict[str, _Node], want: dict[str, _Node]) -> list[str]:
    missing = sorted(want.keys() - got.keys())
    extra = sorted(got.keys() - want.keys())
    differ = sorted(key for key in want.keys() & got.keys() if want[key] != got[key])
    return [
        *(f"`{key}` is missing" for key in missing),
        *(f"`{key}` should not be there" for key in extra),
        *(f"`{key}` differs" for key in differ),
    ]


# --- plans: the one checker and the one applier ------------------------------------------


class PlanRefused(Exception):
    """A plan :func:`check_plan` refuses before anything is written.

    The message is the bare problem, starting with what the plan does
    (``returns `a.yml`, which resolves outside the root``), for the caller to
    wrap with the entry it belongs to.
    """


class PlanApplyFailed(Exception):
    """:func:`apply_plan` failed part-way and undid what it had done; the message says where.

    The message names the action and the path it failed on, with the error
    (``writing `a/b.yml` fails (NotADirectoryError: ...)``), and ends with the
    :func:`undo_outcome`; the error itself is the ``__cause__``.
    ``not_restored`` is what :meth:`PlanUndo.restore` returned: empty when the
    tree is as it was before the plan.
    """

    def __init__(self, message: str, not_restored: list[str]) -> None:
        super().__init__(message)
        self.not_restored = not_restored


@dataclass(frozen=True)
class CheckedPlan:
    """A plan :func:`check_plan` holds to its rules, ready for :func:`apply_plan`.

    ``moves`` holds ``(source, destination)`` pairs and ``changes`` the
    ``(key, bytes or None)`` writes and deletes, each path relative to
    ``root`` as the plan spells it.
    """

    root: Path
    moves: tuple[tuple[str, str], ...]
    changes: tuple[tuple[str, bytes | None], ...]

    def shown(self) -> list[str]:
        """What the plan changes, one line each: ``old → new`` for a move, else the key."""
        return [
            *sorted(f"{source} → {destination}" for source, destination in self.moves),
            *sorted(key for key, _ in self.changes),
        ]


_GIVE = "give bytes, or None to delete, or a str naming the relative path it moves from"


def check_plan(plan: dict[object, object], root: Path) -> CheckedPlan:
    """Hold ``plan``, the dict ``plan(root)`` returned, to the plan rules on ``root``.

    Every key and move source is a relative POSIX path without ``..``, and the
    chain of directories to it stays inside ``root``: no symlinked directory,
    no directory holding a ``.git`` entry. A value is bytes (write), ``None``
    (delete) or a single-line relative path the key moves from. A write never
    lands on a link or a directory, and a delete names a file or a link that
    exists. A move source exists and its destination does not; no move path
    equals or lies in another, a directory moved holds no ``.git`` at any
    depth, and a write or delete lies inside no move source and holds no move
    path, though it may lie inside a move destination, where it is judged on
    the tree the moves leave. Raises :class:`PlanRefused` naming the first
    problem; reads the tree and never writes.
    """
    moves: list[tuple[str, str, PurePosixPath, PurePosixPath]] = []
    changes: list[tuple[str, bytes | None, PurePosixPath]] = []
    for key, value in plan.items():
        if not isinstance(key, str) or not key:
            raise PlanRefused(f"returns the key {key!r}; every key is a relative POSIX path")
        path = _plan_path(key)
        if path is None:
            raise PlanRefused(f"returns `{key}`; every key is a relative path inside the root")
        if isinstance(value, str):
            source = _plan_path(value)
            if source is None:
                raise PlanRefused(f"maps `{key}` to the str {value!r}; {_GIVE}")
            moves.append((value, key, source, path))
        elif value is None or isinstance(value, bytes):
            changes.append((key, value, path))
        else:
            raise PlanRefused(f"maps `{key}` to {type(value).__name__}; {_GIVE}")

    endpoints = [
        (path, f"moves `{key}` from `{text}`")
        for text, key, source, destination in moves
        for path in (source, destination)
    ]
    for index, (path, says) in enumerate(endpoints):
        for other, other_says in endpoints[index + 1 :]:
            if _overlap(path, other):
                pair = says if says == other_says else f"{says} and {other_says.split(' ', 1)[1]}"
                raise PlanRefused(
                    f"{pair}, whose paths overlap; every move path lies apart from every other"
                )
    for text, key, source, destination in moves:
        says = f"moves `{key}` from `{text}`"
        _check_chain(root, source, says)
        _check_chain(root, destination, says)
        held = _lstat(root.joinpath(*source.parts))
        if held is None:
            raise PlanRefused(f"{says}, which does not exist")
        if _lstat(root.joinpath(*destination.parts)) is not None:
            raise PlanRefused(f"{says}, but `{key}` already exists")
        if stat.S_ISDIR(held.st_mode):
            nested = _git_inside(root.joinpath(*source.parts))
            if nested is not None:
                raise PlanRefused(
                    f"{says}, a directory holding `{nested}`; a move never carries "
                    "another git repository"
                )

    for key, value, path in changes:
        says = f"returns `{key}`"
        for _text, _key, source, destination in moves:
            if _overlap(path, source):
                raise PlanRefused(
                    f"{says}, which lies in or holds the move source `{source}`; "
                    "write where the move leaves it"
                )
            if path != destination and destination.is_relative_to(path):
                raise PlanRefused(f"{says}, which holds the move destination `{destination}`")
        physical = _after_moves(path, moves)
        _check_chain(root, physical, says)
        held = _lstat(root.joinpath(*physical.parts))
        if held is not None and stat.S_ISDIR(held.st_mode):
            raise PlanRefused(f"{says}, which is a directory, not a file")
        if value is None and held is None:
            raise PlanRefused(f"deletes `{key}`, which does not exist")
        if value is not None and held is not None and stat.S_ISLNK(held.st_mode):
            raise PlanRefused(
                f"writes `{key}`, which is a symlink; a step writes files, never through a link"
            )
    return CheckedPlan(
        root=root,
        moves=tuple((text, key) for text, key, _source, _destination in moves),
        changes=tuple((key, value) for key, value, _path in changes),
    )


def _plan_path(text: str) -> PurePosixPath | None:
    """``text`` as a relative path inside the root, or None when it is not one."""
    if not text or any(mark in text for mark in "\n\r\0"):
        return None
    path = PurePosixPath(text)
    if path.is_absolute() or Path(text).is_absolute() or ".." in path.parts or not path.parts:
        return None
    return path


def _overlap(one: PurePosixPath, other: PurePosixPath) -> bool:
    return one.is_relative_to(other) or other.is_relative_to(one)


def _after_moves(
    path: PurePosixPath, moves: list[tuple[str, str, PurePosixPath, PurePosixPath]]
) -> PurePosixPath:
    """Where ``path`` lies before the moves: inside a destination, it is in the source."""
    for _text, _key, source, destination in moves:
        if path != destination and path.is_relative_to(destination):
            return source / path.relative_to(destination)
    return path


def _check_chain(root: Path, path: PurePosixPath, says: str) -> None:
    """Refuse a path whose directories pass a symlink or hold a ``.git`` entry."""
    if ".git" in path.parts:
        raise PlanRefused(f"{says}, which lies in a different git repository than the root")
    for depth in range(1, len(path.parts)):
        directory = root.joinpath(*path.parts[:depth])
        held = _lstat(directory)
        if held is None:
            return
        if stat.S_ISLNK(held.st_mode):
            if not directory.resolve().is_relative_to(root.resolve()):
                raise PlanRefused(f"{says}, which resolves outside the root")
            raise PlanRefused(
                f"{says}, which passes through the symlinked directory "
                f"`{PurePosixPath(*path.parts[:depth])}`"
            )
        if not stat.S_ISDIR(held.st_mode):
            return
        if _lstat(directory / ".git") is not None:
            raise PlanRefused(f"{says}, which lies in a different git repository than the root")


def _lstat(path: Path) -> os.stat_result | None:
    try:
        return path.lstat()
    except (FileNotFoundError, NotADirectoryError):
        return None


def _git_inside(directory: Path) -> str | None:
    """The first ``.git`` entry at any depth under ``directory``, relative to its parent."""
    for dirpath, dirnames, filenames in os.walk(directory, followlinks=False):
        if ".git" in dirnames or ".git" in filenames:
            found = Path(dirpath) / ".git"
            return found.relative_to(directory.parent).as_posix()
        dirnames.sort()
    return None


def apply_plan(checked: CheckedPlan, *, replace: Callable[..., None] = atomic_replace) -> PlanUndo:
    """Apply ``checked``: every move, then every write and delete, then prune.

    Missing parent directories are created; a rewritten file keeps its mode
    and a new one gets ``0o644``; a directory a move or delete leaves empty is
    removed, up to the root. Returns the :class:`PlanUndo` that puts the tree
    back, for a caller whose own next step fails. When applying fails part-way,
    the changes are undone first and :class:`PlanApplyFailed` raised, which
    names every path that could not be put back.
    Every file is written whole by ``replace``, called as
    ``replace(path, data, mode=mode)``: by default
    :func:`~osprey_connectors.safety_file.atomic_replace`.
    """
    undo = PlanUndo(checked.root, replace)
    doing = ""
    try:
        for source, destination in checked.moves:
            doing = f"moving `{source}` to `{destination}`"
            undo.move(source, destination)
        for key, value in checked.changes:
            doing = f"{'deleting' if value is None else 'writing'} `{key}`"
            undo.change(key, value)
        doing = "removing the directories the plan leaves empty"
        undo.prune(
            [source for source, _ in checked.moves]
            + [key for key, value in checked.changes if value is None]
        )
    except Exception as exc:
        left = undo.restore()
        raise PlanApplyFailed(
            f"{doing} fails ({type(exc).__name__}: {exc}); {undo_outcome(checked.root, left)}", left
        ) from exc
    return undo


def undo_outcome(root: Path, not_restored: list[str]) -> str:
    """What became of a failed step's changes, given what :meth:`PlanUndo.restore` returned."""
    if not not_restored:
        return "its changes were undone"
    paths = ", ".join(f"`{path}`" for path in not_restored)
    return f"its changes could not all be undone; not as before in `{root}`: {paths}"


#: The mode of a file a plan creates; a rewritten file keeps its own.
_NEW_FILE_MODE = 0o644

#: What lay at a path before a plan: ``file`` or ``link``, its bytes or target, its mode.
_Held = tuple[str, bytes | str, int]


class PlanUndo:
    """What :func:`apply_plan` changed, in the order it changed it, to put back."""

    def __init__(self, root: Path, replace: Callable[..., None] = atomic_replace) -> None:
        self._root = root
        self._replace = replace
        self._moved: list[tuple[Path, Path]] = []
        self._move_dirs: list[Path] = []
        self._held: list[tuple[Path, _Held | None]] = []
        self._write_dirs: list[Path] = []
        self._removed: list[tuple[Path, int]] = []
        self._not_restored: list[str] = []

    def move(self, source: str, destination: str) -> None:
        old, new = self._root / source, self._root / destination
        self._make_parents(new, self._move_dirs)
        os.rename(old, new)
        self._moved.append((old, new))

    def change(self, key: str, value: bytes | None) -> None:
        target = self._root / key
        held = _lstat(target)
        if held is None:
            self._held.append((target, None))
        elif stat.S_ISLNK(held.st_mode):
            self._held.append((target, ("link", os.readlink(target), 0)))
        else:
            self._held.append((target, ("file", target.read_bytes(), held.st_mode & 0o7777)))
        if value is None:
            target.unlink()
            return
        self._make_parents(target, self._write_dirs)
        mode = _NEW_FILE_MODE if held is None else held.st_mode & 0o7777
        self._replace(target, value, mode=mode)

    def prune(self, paths: list[str]) -> None:
        for path in paths:
            directory = (self._root / path).parent
            while directory != self._root and self._root in directory.parents:
                held = _lstat(directory)
                if held is None or not stat.S_ISDIR(held.st_mode) or any(directory.iterdir()):
                    break
                directory.rmdir()
                self._removed.append((directory, held.st_mode & 0o7777))
                directory = directory.parent

    def restore(self) -> list[str]:
        """Undo every step :func:`apply_plan` took; the paths that are not as they were.

        The list is empty exactly when every step was undone. A path is
        relative to the root and names a place that differs from the tree
        before the plan: what is missing or changed there, or what still lies
        where nothing did. A move that cannot be undone names both its places.
        One path that cannot be put back keeps no other from being put back.
        """
        left: list[Path] = []
        for directory, mode in reversed(self._removed):
            try:
                directory.mkdir()
                directory.chmod(mode)
            except OSError:
                left.append(directory)
        for target, held in reversed(self._held):
            try:
                if held is None:
                    if _lstat(target) is not None:
                        target.unlink()
                elif held[0] == "link":
                    if _lstat(target) is not None:
                        target.unlink()
                    os.symlink(held[1], target)
                else:
                    self._replace(target, cast(bytes, held[1]), mode=held[2])
            except OSError:
                if not _is_as_held(target, held):
                    left.append(target)
        left += _remove_created(self._write_dirs)
        for old, new in reversed(self._moved):
            try:
                os.rename(new, old)
            except OSError:
                left.append(old)
                if not _is_as_held(new, None):
                    left.append(new)
            else:
                # What could not be put back inside the moved directory went back with it.
                left = [
                    old / path.relative_to(new) if path.is_relative_to(new) else path
                    for path in left
                ]
        left += _remove_created(self._move_dirs)
        self._not_restored += sorted({path.relative_to(self._root).as_posix() for path in left})
        self._removed, self._held, self._moved = [], [], []
        self._write_dirs, self._move_dirs = [], []
        return list(self._not_restored)

    def _make_parents(self, target: Path, created: list[Path]) -> None:
        missing = [d for d in (target.parent, *target.parent.parents) if _lstat(d) is None]
        for directory in reversed(missing):
            directory.mkdir()
            created.append(directory)


def _remove_created(created: list[Path]) -> list[Path]:
    """Remove the directories a plan created, innermost first; those still there."""
    left: list[Path] = []
    for directory in reversed(created):
        try:
            directory.rmdir()
        except FileNotFoundError:
            continue
        except OSError:
            left.append(directory)
    return left


def _is_as_held(target: Path, held: _Held | None) -> bool:
    """Whether ``target`` is what ``held`` says it was; False when it cannot be read."""
    try:
        now = _lstat(target)
        if held is None or now is None:
            return held is None and now is None
        kind, content, mode = held
        if kind == "link":
            return stat.S_ISLNK(now.st_mode) and os.readlink(target) == content
        return (
            stat.S_ISREG(now.st_mode)
            and now.st_mode & 0o7777 == mode
            and target.read_bytes() == content
        )
    except OSError:
        return False
