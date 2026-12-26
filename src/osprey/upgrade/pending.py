"""Which ledger entries above a row's stamp still have work, and how hard each one stops a run.

:func:`pending` judges the entries that take one row from its stamp to the
format the installed ledger reaches. It walks them **in format order** and runs
entry code only up to and including the first entry that has work, because each
entry is written for the tree the format before it leaves. Every later entry is
``not_reached`` and its code is never loaded. Only entries above the stamp are
loaded at all, so a current row runs no entry code.

**Has work.** An automatic entry has work when ``plan(root)`` returns a
non-empty dict, each key a path whose value is new bytes, ``None`` (delete) or
the ``str`` path it moves from; the values are held to their rules when the
plan is applied, not here. A guided entry has work when ``remaining(root)``
returns a non-empty list, whose sentences are what is left by hand. A notice never has work and
runs no code.

**Verdicts.** An entry with work is ``block``, unless it names ``warn_from``
and the running release is known and lies in ``warn_from <= release <
refuse_from``, which makes it ``warn``. An unknown running release grants no
window. An entry without work is ``none``; a notice before the first entry with
work is ``notice``. Entry code that fails to load, raises, or answers in the
wrong shape is ``block``, with one sentence naming the entry and what went
wrong, never a traceback. A ``ValueError`` whose message names a file of the
row is the entry's refusal, and the message is the sentence. For anything else
code raises, the sentence also names the first file matching the entry's
``files`` that does not load, if there is one.

Row-level states (a newer or unreadable stamp, an unknown row, an unloadable
ledger) are judged by the callers before they call :func:`pending`.
"""

from __future__ import annotations

import json
import os
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Literal, cast

import yaml

from osprey.upgrade.stamp import UNSTAMPED_FORMAT, row_format
from osprey_facility.ledger import (
    EntryCodeUnloadable,
    LedgerEntry,
    entries_between,
    load_entry_function,
)

if TYPE_CHECKING:
    from osprey.upgrade.locate import RowLocation

__all__ = [
    "EntryCodeError",
    "Pending",
    "Verdict",
    "entry_answer",
    "entry_name",
    "pending",
    "running_release",
]

Verdict = Literal["block", "warn", "notice", "none", "not_reached"]

#: The code file and function each kind of entry runs.
_CODE = {"automatic": ("step.py", "plan"), "guided": ("check.py", "remaining")}


@dataclass(frozen=True)
class Pending:
    """One entry above a row's stamp, judged.

    ``left`` holds what is left by hand for a guided entry with work, or the
    one sentence saying why the entry's code could not answer; it is empty
    otherwise. ``answer`` is what the entry's code answered, the plan dict or
    the guided sentences, so whoever acts on the entry never runs its code a
    second time; it is ``None`` when the code did not run or could not answer.
    """

    entry: LedgerEntry
    has_work: bool
    left: list[str]
    verdict: Verdict
    answer: dict[object, object] | list[str] | None = None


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

    Raises :class:`EntryCodeError` when the entry kind runs no code, the file
    cannot be read or run, or it defines no such function.
    """
    if entry.kind not in _CODE:
        raise EntryCodeError(f"{entry_name(entry)}: a {entry.kind} entry runs no code")
    filename, function_name = _CODE[entry.kind]
    try:
        return load_entry_function(entry.path / filename, function_name)
    except EntryCodeUnloadable as exc:
        raise EntryCodeError(f"{entry_name(entry)}: {exc}") from exc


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
    after = UNSTAMPED_FORMAT if read is None else row_format(read)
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
        return Pending(entry, has_work=False, left=[], verdict="none", answer=answer)
    verdict: Verdict = "warn" if _in_window(entry, release) else "block"
    left = answer if isinstance(answer, list) else []
    return Pending(entry, has_work=True, left=left, verdict=verdict, answer=answer)


def entry_answer(entry: LedgerEntry, root: Path) -> dict[object, object] | list[str]:
    """What ``entry``'s code answers on ``root``: the plan dict, or the guided sentences.

    Raises :class:`EntryCodeError` when the code cannot be loaded, refuses (the
    message is then the entry's own), raises anything else (the message then
    names the first of the entry's ``files`` that does not load), or answers in
    a shape other than its kind's: a dict for ``plan`` (its keys and values are
    checked when it is applied), a list of strings for ``remaining``.
    """
    function = _entry_function(entry)
    _filename, name = _CODE[entry.kind]
    try:
        answer = function(root)
    except Exception as exc:  # entry code may fail any way; report it
        if type(exc) is ValueError and _names_a_file(str(exc), root):
            raise EntryCodeError(f"{entry_name(entry)}: {exc}") from exc
        broken = _first_unloadable(entry, root)
        repair = f"; `{broken}` does not load, so repair that file" if broken else ""
        raise EntryCodeError(
            f"{entry_name(entry)}: `{name}(root)` raises {type(exc).__name__}: {exc}{repair}"
        ) from exc
    if entry.kind == "automatic":
        if not isinstance(answer, dict):
            raise EntryCodeError(
                f"{entry_name(entry)}: `plan(root)` returns {type(answer).__name__}, "
                "not a dict of paths to bytes, None or the path a file moves from"
            )
        return cast(dict[object, object], answer)
    if not (isinstance(answer, list) and all(isinstance(item, str) for item in answer)):
        raise EntryCodeError(
            f"{entry_name(entry)}: `remaining(root)` returns {answer!r}, not a list of sentences"
        )
    return answer


def _names_a_file(sentence: str, root: Path) -> bool:
    """Whether a word of *sentence* is the path of a file below *root*."""
    words = (word.strip("`'\",;:()").rstrip(".") for word in sentence.split())
    return any(word and os.path.isfile(root / word) for word in words)


def _first_unloadable(entry: LedgerEntry, root: Path) -> str | None:
    """The first YAML or JSON file one of ``entry``'s ``files`` matches that does not load.

    Files below a hidden directory no glob spells, an environment or a git
    directory, are not the repository's own and are passed over.
    """
    for pattern in entry.files:
        spelled = pattern.split("/")
        for path in sorted(root.glob(pattern)):
            rel = path.relative_to(root)
            if any(part.startswith(".") and part not in spelled for part in rel.parts):
                continue
            if path.is_file() and not _loads(path):
                return rel.as_posix()
    return None


class _LocalTags(yaml.SafeLoader):
    """Loads a value under a tag its reader defines, such as ``!reference``, as the plain value."""


def _plain(loader: yaml.SafeLoader, _tag: str, node: yaml.Node) -> object:
    if isinstance(node, yaml.MappingNode):
        return loader.construct_mapping(node, deep=True)
    if isinstance(node, yaml.SequenceNode):
        return loader.construct_sequence(node, deep=True)
    return node.value


_LocalTags.add_multi_constructor("!", _plain)


def _load_every_document(text: str) -> object:
    return list(yaml.load_all(text, Loader=_LocalTags))


def _loads(path: Path) -> bool:
    """Whether ``path`` loads as the YAML or JSON its suffix says; a file of another kind does.

    A YAML file may hold several documents and tags of its reader's own.
    """
    load: Callable[[str], object]
    if path.suffix in (".yml", ".yaml"):
        load = _load_every_document
    elif path.suffix == ".json":
        load = json.loads
    else:
        return True
    try:
        load(path.read_bytes().decode("utf-8"))
    except Exception:  # a loader raises whatever the value it stumbles over raises
        return False
    return True


def _in_window(entry: LedgerEntry, release: tuple[int, int] | None) -> bool:
    if entry.warn_from is None or release is None:
        return False
    return _date(entry.warn_from) <= release < _date(entry.refuse_from)


def _date(text: str) -> tuple[int, int]:
    year, month = text.split(".")
    return int(year), int(month)


def entry_name(entry: LedgerEntry) -> str:
    """How a sentence about the run names ``entry``: its row and its folder."""
    return f"{entry.row} entry `{entry.path.name}`"
