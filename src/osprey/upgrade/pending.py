"""Which ledger entries above a row's stamp still have work, and how hard each one stops a run.

:func:`pending` judges the entries that take one row from its stamp to the
format the installed ledger reaches. It walks them **in format order** and runs
entry code only up to and including the first entry that has work, because each
entry is written for the tree the format before it leaves. Every later entry is
``not_reached`` and its code is never loaded. Only entries above the stamp are
loaded at all, so a current row runs no entry code.

**Has work.** An automatic entry has work when ``plan(root)`` returns a
non-empty dict; a guided entry when ``remaining(root)`` returns a non-empty
list, whose sentences are what is left by hand. A notice never has work and
runs no code.

**Verdicts.** An entry with work is ``block``, unless it names ``warn_from``
and the running release is known and lies in ``warn_from <= release <
refuse_from``, which makes it ``warn``. An unknown running release grants no
window. An entry without work is ``none``; a notice before the first entry with
work is ``notice``. Entry code that fails to load, raises, or answers in the
wrong shape is ``block``, with one sentence naming the entry and what went
wrong, never a traceback.

Row-level states (a newer or unreadable stamp, an unknown row, an unloadable
ledger) are judged by the callers before they call :func:`pending`.
"""

from __future__ import annotations

import sys
import types
import uuid
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Literal, cast

from osprey_facility.ledger import LedgerEntry, entries_between

if TYPE_CHECKING:
    from osprey.upgrade.locate import RowLocation

__all__ = ["EntryCodeError", "Pending", "Verdict", "entry_answer", "pending", "running_release"]

Verdict = Literal["block", "warn", "notice", "none", "not_reached"]

#: The code file and function each kind of entry runs.
_CODE = {"automatic": ("step.py", "plan"), "guided": ("check.py", "remaining")}

#: The format a row without a stamp, or a stamp without the row, stands at.
_UNSTAMPED_FORMAT = 1


@dataclass(frozen=True)
class Pending:
    """One entry above a row's stamp, judged.

    ``left`` holds what is left by hand for a guided entry with work, or the
    one sentence saying why the entry's code could not answer; it is empty
    otherwise.
    """

    entry: LedgerEntry
    has_work: bool
    left: list[str]
    verdict: Verdict


class EntryCodeError(Exception):
    """An entry's code could not be loaded or did not answer; the message is the sentence."""


def running_release(version: str | None = None) -> tuple[int, int] | None:
    """The ``(year, month)`` of ``version``, by default the running OSPREY's.

    ``None`` when the version cannot be read as a release: unparseable, or the
    ``0.0.0+unknown`` an installation without metadata reports.
    """
    from packaging.version import InvalidVersion, Version

    if version is None:
        import osprey

        version = str(osprey.__version__)
    try:
        parts = Version(version).release
    except InvalidVersion:
        return None
    if len(parts) < 2 or parts[0] == 0:
        return None
    return parts[0], parts[1]


def _entry_function(entry: LedgerEntry) -> Callable[[Path], object]:
    """The ``plan`` or ``remaining`` function of ``entry``, loaded from its folder.

    The file runs as a module under a name no import can see afterwards.
    Raises :class:`EntryCodeError` when the entry kind runs no code, the file
    cannot be read or run, or it defines no such function.
    """
    if entry.kind not in _CODE:
        raise EntryCodeError(f"{_name(entry)}: a {entry.kind} entry runs no code")
    filename, function_name = _CODE[entry.kind]
    path = entry.path / filename
    module_name = f"_osprey_ledger_entry_{uuid.uuid4().hex}"
    module = types.ModuleType(module_name)
    module.__file__ = str(path)
    sys.modules[module_name] = module
    try:
        exec(compile(path.read_bytes(), str(path), "exec"), module.__dict__)
    except Exception as exc:  # entry code may fail any way; report it
        raise EntryCodeError(
            f"{_name(entry)}: `{filename}` fails to load ({type(exc).__name__}: {exc})"
        ) from exc
    finally:
        sys.modules.pop(module_name, None)
    function = getattr(module, function_name, None)
    if not callable(function):
        raise EntryCodeError(f"{_name(entry)}: `{filename}` defines no `{function_name}(root)`")
    return cast(Callable[[Path], object], function)


def pending(
    location: RowLocation,
    entries: Iterable[LedgerEntry],
    running_release: tuple[int, int] | None,
) -> list[Pending]:
    """Judge the entries of ``location``'s row between its stamp and its current format.

    ``entries`` is the row's loaded ledger; ``running_release`` is the
    ``(year, month)`` of the running release, or ``None`` when it is unknown.
    Entry code runs on ``location.root``.
    """
    root = location.root
    if root is None:
        raise ValueError(f"the {location.row} row has no root to judge its entries on")
    read = location.read
    stamped = read.number if read is not None and read.number is not None else None
    after = _UNSTAMPED_FORMAT if stamped is None else stamped
    judged: list[Pending] = []
    stopped = False
    for entry in entries_between(entries, after, location.current):
        if stopped:
            judged.append(Pending(entry, has_work=False, left=[], verdict="not_reached"))
            continue
        if entry.kind == "notice":
            judged.append(Pending(entry, has_work=False, left=[], verdict="notice"))
            continue
        item = _judge(entry, root, running_release)
        judged.append(item)
        stopped = item.has_work
    return judged


def _judge(entry: LedgerEntry, root: Path, release: tuple[int, int] | None) -> Pending:
    try:
        answer = entry_answer(entry, root)
    except EntryCodeError as exc:
        return Pending(entry, has_work=True, verdict="block", left=[str(exc)])
    if not answer:
        return Pending(entry, has_work=False, left=[], verdict="none")
    verdict: Verdict = "warn" if _in_window(entry, release) else "block"
    left = answer if isinstance(answer, list) else []
    return Pending(entry, has_work=True, left=left, verdict=verdict)


def entry_answer(entry: LedgerEntry, root: Path) -> dict[object, object] | list[str]:
    """What ``entry``'s code answers on ``root``: the plan dict, or the guided sentences.

    Raises :class:`EntryCodeError` when the code cannot be loaded, raises, or
    answers in a shape other than its kind's: a dict for ``plan``, a list of
    strings for ``remaining``.
    """
    function = _entry_function(entry)
    _filename, name = _CODE[entry.kind]
    try:
        answer = function(root)
    except Exception as exc:  # entry code may fail any way; report it
        raise EntryCodeError(
            f"{_name(entry)}: `{name}(root)` raises {type(exc).__name__}: {exc}"
        ) from exc
    if entry.kind == "automatic":
        if not isinstance(answer, dict):
            raise EntryCodeError(
                f"{_name(entry)}: `plan(root)` returns {type(answer).__name__}, "
                "not a dict of paths to bytes or None"
            )
        return cast(dict[object, object], answer)
    if not (isinstance(answer, list) and all(isinstance(item, str) for item in answer)):
        raise EntryCodeError(
            f"{_name(entry)}: `remaining(root)` returns {answer!r}, not a list of sentences"
        )
    return answer


def _in_window(entry: LedgerEntry, release: tuple[int, int] | None) -> bool:
    if entry.warn_from is None or release is None:
        return False
    return _date(entry.warn_from) <= release < _date(entry.refuse_from)


def _date(text: str) -> tuple[int, int]:
    year, month = text.split(".")
    return int(year), int(month)


def _name(entry: LedgerEntry) -> str:
    return f"{entry.row} entry `{entry.path.name}`"
