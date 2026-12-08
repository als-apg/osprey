"""The stored runs an account removed from the OPTIMIZER panel's history of runs.

The optimizer service keeps every stored run and offers no way to delete one.
What the panel calls "Remove from history" is a list kept here instead, one per
account: the runs it names stay on the service, where the agent's tools still
read them, and the panel leaves them out of the history it draws. "Put back"
takes a run off the list again.

``GET /relay/hidden-runs`` answers ``{"hidden": [...]}``, the sorted list of the
account the auth gate matched (:func:`~osprey.interfaces.optimizer_web.relay.request_owner`).
Sessions that name no account share one list. A list that cannot be read is an
empty one: the panel then draws every run, which is what it drew before.

``POST /relay/hidden-runs`` takes ``{"hide": [...], "show": [...]}`` (either key
may be absent), adds the ``hide`` ids, then removes the ``show`` ids, and answers
the list after the change. A body or an id of the wrong shape is a 422, and no
writable state directory is a 503; both say why in a plain-text ``detail``.

A run id is the ``"<environment>/<timestamp>"`` of the service's ``results``
routes. Ids are compared as text; nothing here asks the service whether a run
exists, so a run that leaves the service stays on the list unseen.

The lists live in :data:`HIDDEN_RUNS_FILE_NAME` in the directory
``OSPREY_STATE_DIR`` names, read per request. Every write replaces the file
whole (:func:`osprey_connectors.safety_file.atomic_replace`) under one
in-process lock, so two changes at once both land. A file that is not the shape
this module writes reads as empty, with a log line, and the next change writes
a good one over it. The file I/O runs in FastAPI's thread pool, off the event
loop: the read route is sync, and the change route awaits only its body.
"""

from __future__ import annotations

import json
import logging
import threading
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException, Request
from fastapi.concurrency import run_in_threadpool

from osprey.interfaces.optimizer_web.relay import request_owner
from osprey.services.auth_sidecar.revocation import STATE_DIR_ENV, state_directory
from osprey_connectors.safety_file import atomic_replace

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/relay")

#: The file the lists live in, inside the state directory.
HIDDEN_RUNS_FILE_NAME = "hidden-runs.json"

#: The ``version`` of the file this module reads and writes.
FILE_VERSION = 1

_FILE_MODE = 0o600

#: The longest run id accepted, in characters.
MAX_ID_LENGTH = 200

#: The most ids one change may name, ``hide`` and ``show`` together.
MAX_IDS_PER_CHANGE = 5000

#: The largest change body read, in bytes: room for the most ids at their longest.
MAX_BODY_BYTES = 2 * MAX_IDS_PER_CHANGE * (MAX_ID_LENGTH + 4)

#: The list of a session that names no account, as it is keyed in the file.
NO_ACCOUNT = ""

_CHANGE_KEYS = ("hide", "show")

#: Held from the read to the write of every change, so none overwrites another.
_write_lock = threading.Lock()


class StorageUnavailable(Exception):
    """No list can be written: the message says what is missing."""


def id_problem(run_id: object) -> str | None:
    """Why ``run_id`` is not a run id, or ``None`` when it is one.

    A run id is two non-empty segments, ``<environment>/<timestamp>``, at most
    :data:`MAX_ID_LENGTH` characters, with no backslash, no control character,
    no ``..`` and no ``.`` segment.
    """
    if not isinstance(run_id, str):
        return "is not a string"
    if len(run_id) > MAX_ID_LENGTH:
        return f"is longer than {MAX_ID_LENGTH} characters"
    if any(ord(c) < 0x20 or 0x7F <= ord(c) <= 0x9F for c in run_id):
        return "holds a control character"
    if "\\" in run_id:
        return "holds a backslash"
    if ".." in run_id:
        return "holds '..'"
    segments = run_id.split("/")
    if len(segments) != 2 or not all(segments):
        return "is not '<environment>/<timestamp>'"
    if "." in segments:
        return "has a '.' segment"
    return None


async def _read_body(request: Request) -> bytes:
    """The request body, read no further than :data:`MAX_BODY_BYTES`.

    Raises:
        HTTPException: 422 when the body is longer.
    """
    raw = bytearray()
    async for chunk in request.stream():
        raw += chunk
        if len(raw) > MAX_BODY_BYTES:
            raise HTTPException(422, f"The body is larger than {MAX_BODY_BYTES} bytes.")
    return bytes(raw)


def _parse_change(raw: bytes) -> tuple[list[str], list[str]]:
    """The ``hide`` and ``show`` ids of a change body.

    Raises:
        HTTPException: 422, with a plain-text ``detail``, when the body or an
            id is not of the shape the module docstring gives.
    """
    try:
        body = json.loads(raw) if raw.strip() else None
    except ValueError:
        raise HTTPException(422, "The body is not JSON.") from None
    if not isinstance(body, dict):
        raise HTTPException(422, 'The body must be a JSON object: {"hide": [...], "show": [...]}.')
    unknown = sorted(set(body) - set(_CHANGE_KEYS))
    if unknown:
        raise HTTPException(422, f"Unknown key {unknown[0]!r}: only 'hide' and 'show' are read.")
    lists: list[list[str]] = []
    for key in _CHANGE_KEYS:
        ids = body.get(key, [])
        if not isinstance(ids, list):
            raise HTTPException(422, f"'{key}' must be a list of run ids.")
        for run_id in ids:
            problem = id_problem(run_id)
            if problem is not None:
                shown = run_id[:MAX_ID_LENGTH] if isinstance(run_id, str) else run_id
                raise HTTPException(422, f"The run id {shown!r} in '{key}' {problem}.")
        lists.append(ids)
    if sum(len(ids) for ids in lists) > MAX_IDS_PER_CHANGE:
        raise HTTPException(422, f"A change names at most {MAX_IDS_PER_CHANGE} run ids.")
    return lists[0], lists[1]


def _file_path() -> Path | None:
    """The lists' file, or ``None`` when ``OSPREY_STATE_DIR`` names no directory."""
    directory = state_directory()
    return None if directory is None else directory / HIDDEN_RUNS_FILE_NAME


def _read(path: Path | None) -> dict[str, set[str]]:
    """Every account's list in the file; ``{}`` when there is none or it is unreadable."""
    if path is None:
        return {}
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return {}
    except (OSError, ValueError) as exc:
        logger.warning("The hidden-runs file %s cannot be read (%s); it reads as empty", path, exc)
        return {}
    try:
        document: Any = json.loads(text)
    except ValueError:
        document = None
    owners = document.get("owners") if isinstance(document, dict) else None
    if (
        not isinstance(document, dict)
        or document.get("version") != FILE_VERSION
        or not isinstance(owners, dict)
    ):
        logger.warning(
            "The hidden-runs file %s is not a version %d document; it reads as empty "
            "and the next change replaces it",
            path,
            FILE_VERSION,
        )
        return {}
    lists: dict[str, set[str]] = {}
    skipped = 0
    for owner, ids in owners.items():
        if not isinstance(ids, list):
            skipped += 1
            continue
        kept = {run_id for run_id in ids if id_problem(run_id) is None}
        skipped += len(ids) - len(kept)
        lists[owner] = kept
    if skipped:
        logger.warning("The hidden-runs file %s holds %d malformed entries, skipped", path, skipped)
    return lists


def _write(path: Path, lists: dict[str, set[str]]) -> None:
    """Replace ``path`` with ``lists``, whole; an account whose list is empty is left out."""
    document = {
        "version": FILE_VERSION,
        "owners": {owner: sorted(ids) for owner, ids in sorted(lists.items()) if ids},
    }
    data = (json.dumps(document, indent=2) + "\n").encode("utf-8")
    atomic_replace(path, data, mode=_FILE_MODE)


def _change(owner: str, hide: list[str], show: list[str]) -> list[str]:
    """Apply ``hide`` then ``show`` to ``owner``'s list, write it, and return it sorted.

    Raises:
        StorageUnavailable: no state directory is named, it does not exist, or
            the file cannot be written in it.
    """
    path = _file_path()
    if path is None:
        raise StorageUnavailable(
            f"{STATE_DIR_ENV} does not name an absolute directory, so the history "
            "of runs cannot be changed."
        )
    if not path.parent.is_dir():
        raise StorageUnavailable(
            f"The state directory {path.parent} ({STATE_DIR_ENV}) does not exist, so the "
            "history of runs cannot be changed."
        )
    with _write_lock:
        lists = _read(path)
        ids = lists.setdefault(owner, set())
        ids.update(hide)
        ids.difference_update(show)
        try:
            _write(path, lists)
        except OSError as exc:
            logger.warning("The hidden-runs file %s cannot be written: %s", path, exc)
            raise StorageUnavailable(
                f"The hidden-runs file cannot be written in {path.parent} "
                f"({exc.strerror or exc}), so the history of runs cannot be changed."
            ) from exc
        return sorted(ids)


def _owner_key(request: Request) -> str:
    return request_owner(request) or NO_ACCOUNT


@router.get("/hidden-runs")
def hidden_runs(request: Request) -> dict[str, list[str]]:
    """The runs this session's account removed from its history, sorted."""
    lists = _read(_file_path())
    return {"hidden": sorted(lists.get(_owner_key(request), set()))}


@router.post("/hidden-runs")
async def change_hidden_runs(request: Request) -> dict[str, list[str]]:
    """Remove runs from this account's history (``hide``) or put them back (``show``).

    Async only to read the body; the file I/O runs in the thread pool.
    """
    hide, show = _parse_change(await _read_body(request))
    try:
        hidden = await run_in_threadpool(_change, _owner_key(request), hide, show)
    except StorageUnavailable as exc:
        raise HTTPException(503, str(exc)) from None
    return {"hidden": hidden}
