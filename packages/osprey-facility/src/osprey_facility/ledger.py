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
``step.py`` (automatic only), ``guide.md`` and ``check.py`` (guided only),
and ``example/before/`` and ``example/after/`` (automatic and guided), each holding at least one file. In one directory the
formats are unique and run without a gap from 2.

``step.py`` defines ``plan(root: Path) -> dict[str, bytes | None]``: keys are
POSIX paths relative to the row's root, values the new bytes, ``None`` deletes
the file, and an empty dict means no work. ``check.py`` defines
``remaining(root: Path) -> list[str]``, one sentence per thing left to do by
hand, empty when done. Neither ever writes. Each file is self-contained: it
never imports ``osprey`` or an ``osprey_*`` package, and imports only the
standard library and ``yaml`` (a deployment entry may also import
``ruamel.yaml``), never relatively.

:func:`load_ledger` checks a whole directory and never raises on content: it
returns the entries that hold and every way the others break, each sentence
naming the entry folder and the rule. It reads entry code only as a syntax tree
(the import rule and the required function) and never executes it.
:func:`_verify_examples` is the one place entry code runs: it checks an entry's
code against its examples, for the ledger check and the ledger tests.
"""

from __future__ import annotations

import ast
import re
import shutil
import sys
import tempfile
import types
import uuid
from collections.abc import Callable, Iterable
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
_STEP = "step.py"
_CHECK = "check.py"
_GUIDE = "guide.md"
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
        problems.extend(_check_code(folder, kind, row))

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
    problems.extend(
        f"the entry is {kind}, so `example/{side}/` holds at least one file "
        f"showing the tree {side} the entry; add it"
        for side in ("before", "after")
        if not _holds_a_file(folder / "example" / side)
    )
    return problems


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


def _verify_examples(entry: LedgerEntry) -> list[str]:
    """Run ``entry``'s code on its examples; every way it misses them, as errors.

    Automatic: ``plan(example/before)`` applied to a copy of ``example/before``
    gives ``example/after`` byte for byte, and ``plan(example/after)`` is
    ``{}``. Guided: ``remaining(example/before)`` lists something and
    ``remaining(example/after)`` is empty. A notice has nothing to run. The
    code always runs on temporary copies, so the examples are never touched;
    hidden files are not part of a tree. Each error starts with the entry folder. Call it on an entry
    :func:`load_ledger` returned: unlike loading, this executes entry code.
    """
    if entry.kind == "automatic":
        problems = _verify_step(entry.path)
    elif entry.kind == "guided":
        problems = _verify_check(entry.path)
    else:
        problems = []
    return [f"{entry.path}: {problem}" for problem in problems]


def _verify_step(folder: Path) -> list[str]:
    plan, failure = _load_function(folder / _STEP, "plan")
    if plan is None:
        return [failure]
    problems: list[str] = []
    with tempfile.TemporaryDirectory() as scratch:
        before = _copy_example(folder, "before", Path(scratch))
        problem = _run_plan(plan, before)
        if problem is None:
            differences = _differences(_tree(before), _tree(folder / "example" / "after"))
            if differences:
                problem = (
                    "`plan(example/before)` applied to `example/before/` does not give "
                    f"`example/after/`: {'; '.join(differences)}; make the step and the "
                    "example agree"
                )
        if problem is not None:
            problems.append(problem)
        after = _copy_example(folder, "after", Path(scratch))
        changes, problem = _call(plan, after, "plan", "example/after")
        if problem is None and changes != {}:
            listed = (
                ", ".join(f"`{key}`" for key in sorted(map(str, changes)))
                if isinstance(changes, dict)
                else repr(changes)
            )
            problem = (
                f"`plan(example/after)` returns {listed}, not `{{}}`; a step finds no "
                "work on a tree it already rewrote"
            )
        if problem is not None:
            problems.append(problem)
    return problems


def _run_plan(plan: Callable[[Path], object], root: Path) -> str | None:
    """Apply ``plan(root)`` to ``root``; the problem when it cannot be applied."""
    changes, problem = _call(plan, root, "plan", "example/before")
    if problem is not None:
        return problem
    if not isinstance(changes, dict):
        return f"`plan` returns {type(changes).__name__}, not a dict of paths to bytes or None"
    return _check_plan(changes, root) or _apply_plan(changes, root)


def _verify_check(folder: Path) -> list[str]:
    remaining, failure = _load_function(folder / _CHECK, "remaining")
    if remaining is None:
        return [failure]
    problems: list[str] = []
    with tempfile.TemporaryDirectory() as scratch:
        for side in ("before", "after"):
            root = _copy_example(folder, side, Path(scratch))
            left, problem = _call(remaining, root, "remaining", f"example/{side}")
            if problem is None:
                problem = _judge_remaining(left, side)
            if problem is not None:
                problems.append(problem)
    return problems


def _judge_remaining(left: object, side: str) -> str | None:
    if not (isinstance(left, list) and all(isinstance(item, str) for item in left)):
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


def _load_function(path: Path, name: str) -> tuple[Callable[[Path], object] | None, str]:
    """``name`` from the file at ``path``, run as a module no import can see afterwards."""
    module_name = f"_osprey_ledger_entry_{uuid.uuid4().hex}"
    module = types.ModuleType(module_name)
    module.__file__ = str(path)
    sys.modules[module_name] = module
    try:
        exec(compile(path.read_bytes(), str(path), "exec"), module.__dict__)
    except Exception as exc:  # entry code may fail any way; report it
        return None, f"`{path.name}` fails to load ({type(exc).__name__}: {exc}); fix it"
    finally:
        sys.modules.pop(module_name, None)
    function = getattr(module, name, None)
    if not callable(function):
        return None, f"`{path.name}` defines no `{name}(root)`; add it"
    return function, ""


def _call(
    function: Callable[[Path], object], root: Path, name: str, side: str
) -> tuple[object, str | None]:
    try:
        return function(root), None
    except Exception as exc:  # entry code may fail any way; report it
        return None, f"`{name}({side})` raises {type(exc).__name__}: {exc}; fix it"


def _copy_example(folder: Path, side: str, scratch: Path) -> Path:
    target = scratch / side
    shutil.copytree(folder / "example" / side, target, symlinks=True)
    return target


def _check_plan(changes: dict, root: Path) -> str | None:
    resolved_root = root.resolve()
    for key, value in changes.items():
        if not isinstance(key, str) or not key:
            return f"`plan` returns the key {key!r}; every key is a relative POSIX path"
        relative = Path(key)
        if relative.is_absolute() or ".." in relative.parts:
            return f"`plan` returns `{key}`; every key is a relative path inside the root"
        if not (root / relative).resolve().is_relative_to(resolved_root):
            return f"`plan` returns `{key}`, which resolves outside the root"
        if value is not None and not isinstance(value, bytes):
            return f"`plan` maps `{key}` to {type(value).__name__}; give bytes, or None to delete"
    return None


def _apply_plan(changes: dict, root: Path) -> str | None:
    for key, value in changes.items():
        path = root / key
        if value is None:
            if not path.is_file():
                return f"`plan` deletes `{key}`, which `example/before/` does not hold"
            path.unlink()
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(value)
    return None


def _tree(directory: Path) -> dict[str, bytes]:
    """Every file under ``directory`` that is not hidden, by POSIX path, with its bytes."""
    return {
        path.relative_to(directory).as_posix(): path.read_bytes()
        for path in sorted(directory.rglob("*"))
        if path.is_file()
        and not any(part.startswith(".") for part in path.relative_to(directory).parts)
    }


def _differences(got: dict[str, bytes], want: dict[str, bytes]) -> list[str]:
    missing = sorted(want.keys() - got.keys())
    extra = sorted(got.keys() - want.keys())
    differ = sorted(key for key in want.keys() & got.keys() if want[key] != got[key])
    return [
        *(f"`{key}` is missing" for key in missing),
        *(f"`{key}` should not be there" for key in extra),
        *(f"`{key}` differs" for key in differ),
    ]
