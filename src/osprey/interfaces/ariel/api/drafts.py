"""ARIEL Draft Entry API — filesystem-based draft store.

Allows the agent (via MCP tool) to pre-fill the web form so a human
can review, edit, and submit manually. Drafts are stored as JSON files
in _agent_data/drafts/ and expire after 1 hour.

A draft is ``<store>/<id>.json``; the artifact gallery may add a
``<store>/<id>-metadata.json`` sidecar beside it. Files copied for a draft by
:func:`stage_draft_files` live in the directory ``<store>/<id>/`` and are removed
with the draft; a file a draft only names elsewhere is never touched. Every route that takes an id
checks it against ``DRAFT_ID_PATTERN`` before touching the store, so a sidecar
id or a traversal id is refused with 422. A draft file that is not valid
JSON, not an object, or not a draft's shape is refused with 422 as well.
Writes are atomic; their temporary files (``.<id>.json.<random>.tmp``) never
match ``draft-*.json``, and the TTL sweep removes the ones a crash left behind.

The web process and the agent's process write the same store. Whatever changes a
written draft (adding files, removal, expiry) holds that draft's lock, ``.<id>.lock``,
from its read to its last write.
"""

from __future__ import annotations

import asyncio
import fcntl
import json
import os
import re
import shutil
import time
import unicodedata
import uuid
from collections.abc import Iterable, Iterator, Sequence
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Any

from fastapi import APIRouter, Form, HTTPException, Request, UploadFile
from fastapi.responses import JSONResponse, Response
from pydantic import BaseModel, ConfigDict, ValidationError

from osprey.interfaces.ariel.api.attachment_response import attachment_response
from osprey.interfaces.common_middleware import OWNER_STATE_KEY
from osprey.services.ariel_search.atomic_json import atomic_write_json
from osprey.services.ariel_search.attachments import (
    AttachmentValidationError,
    validate_file_size,
)
from osprey.services.ariel_search.screen_record import (
    ScreenRecord,
    parse_record,
    records_in,
    write_record_list,
)
from osprey.utils.owner_header import owner_from_header
from osprey_connectors.logger import get_logger
from osprey_connectors.workspace import resolve_shared_data_root

logger = get_logger("ariel.drafts")


# Drafts directory is resolved lazily so OSPREY_CONFIG changes (via
# site_config) are respected at access time, not import time. We expose it
# as a helper function rather than a module-level __getattr__ because PEP-562
# __getattr__ only fires on external `module.NAME` lookups — bare-name
# references inside this module would NameError. The matching `entry.py`
# pattern uses `_get_drafts_dir`; tests monkeypatch `_drafts_dir` to redirect.
def _drafts_dir() -> Path:
    return resolve_shared_data_root() / "drafts"


draft_router = APIRouter(prefix="/api")


class DraftCreateRequest(BaseModel):
    """Request body for creating a draft."""

    subject: str
    details: str
    author: str | None = None
    logbook: str | None = None
    shift: str | None = None
    tags: list[str] | None = None


class DraftCreateResponse(BaseModel):
    """Response after creating a draft."""

    draft_id: str
    message: str


class DraftFilesForm(BaseModel):
    """The files of a multipart draft request.

    ``records`` are the files the caller offers as screen or tool records: one that is
    not a valid record is refused, where the same file in ``files`` is an
    ordinary attachment. A key the form does not define is refused (422).
    """

    model_config = ConfigDict(extra="forbid")

    files: list[UploadFile] = []
    records: list[UploadFile] = []


class ScreenDraftForm(DraftFilesForm):
    """Multipart form of a draft made from a screen; ``tags`` is comma-separated."""

    subject: str
    details: str = ""
    author: str | None = None
    logbook: str | None = None
    shift: str | None = None
    tags: str = ""


class DraftAddFilesForm(DraftFilesForm):
    """Multipart form that adds files to a draft."""

    draft_id: str


class ScreenDraftResponse(BaseModel):
    """The caller's open draft, see :func:`open_draft`, if there is one."""

    draft: str | None = None


class DraftResponse(BaseModel):
    """Full draft data returned to the frontend."""

    draft_id: str
    subject: str
    details: str
    author: str | None = None
    logbook: str | None = None
    shift: str | None = None
    tags: list[str] | None = None
    attachment_paths: list[str] | None = None
    metadata: dict | None = None
    fields: dict[str, Any] | None = None


class DraftSummary(BaseModel):
    """One row of the Drafts mailbox."""

    draft_id: str
    subject: str | None = None
    author: str | None = None
    logbook: str | None = None
    created_at: str
    staged_by: str | None = None
    attachment_count: int = 0


class DraftListResponse(BaseModel):
    """Every unexpired draft, newest first."""

    drafts: list[DraftSummary]


DRAFT_TTL_SECONDS = 3600  # 1 hour

#: The only draft id shape the routes accept (C-DRAFT-ID).
DRAFT_ID_PATTERN = re.compile(r"draft-[0-9a-f]{12}")

SIDECAR_SUFFIX = "-metadata"

#: Keys of the draft file that no response carries: who made the draft, and
#: whether it was made from a logged CANOPY screen or tool.
OWNER_KEY = "owner"
FROM_SCREEN_KEY = "from_screen"

#: The longest file name the usual filesystems accept.
_MAX_FILENAME_BYTES = 255

#: The temporary files ``atomic_write_json`` leaves behind only when a writer dies.
TEMP_PATTERN = re.compile(rf"\.{DRAFT_ID_PATTERN.pattern}\.json\.[^/]+\.tmp")

#: A draft's lock file. It is there while the lock is held, and after a holder died.
_LOCK_PATTERN = re.compile(rf"\.({DRAFT_ID_PATTERN.pattern})\.lock")


class DraftCorrupt(ValueError):
    """A draft file exists but is not a readable draft."""

    def __init__(self, draft_id: str, reason: str) -> None:
        super().__init__(f"Draft {draft_id} is unreadable: {reason}")
        self.draft_id = draft_id
        self.reason = reason


def is_draft_id(value: str) -> bool:
    """Return whether ``value`` is a well-formed draft id."""
    return DRAFT_ID_PATTERN.fullmatch(value) is not None


def _require_draft_id(draft_id: str) -> str:
    """Refuse a malformed id with 422 before any filesystem access."""
    if not is_draft_id(draft_id):
        raise HTTPException(status_code=422, detail="Invalid draft id")
    return draft_id


def _ensure_drafts_dir() -> Path:
    """Ensure the drafts directory exists and return its path."""
    drafts_dir = _drafts_dir()
    drafts_dir.mkdir(parents=True, exist_ok=True)
    return drafts_dir


def _draft_paths(drafts_dir: Path, draft_id: str) -> tuple[Path, Path]:
    """The draft JSON and its sidecar, both built from a validated id."""
    return drafts_dir / f"{draft_id}.json", drafts_dir / f"{draft_id}{SIDECAR_SUFFIX}.json"


def _files_dir(drafts_dir: Path, draft_id: str) -> Path:
    """The directory of the files copied for a draft, built from a validated id."""
    return drafts_dir / draft_id


def _remove_files(drafts_dir: Path, draft_id: str) -> None:
    shutil.rmtree(_files_dir(drafts_dir, draft_id), ignore_errors=True)


def _remove_draft(drafts_dir: Path, draft_id: str) -> None:
    """Remove a draft, its sidecar and its copied files. The caller holds its lock.

    Raises:
        FileNotFoundError: There is no such draft.
    """
    draft_path, sidecar_path = _draft_paths(drafts_dir, draft_id)
    draft_path.unlink()
    sidecar_path.unlink(missing_ok=True)
    _remove_files(drafts_dir, draft_id)


@contextmanager
def _draft_lock(drafts_dir: Path, draft_id: str, *, wait: bool = True) -> Iterator[None]:
    """Hold one draft's lock, against other threads and other processes.

    The holder removes the lock file before it lets go, so whoever waited for it
    has the lock of a removed file and starts again.

    Args:
        drafts_dir: The draft store, which must exist.
        draft_id: The draft, a validated id.
        wait: Block until the lock is free. Use a thread in async code.

    Raises:
        BlockingIOError: ``wait`` is false and somebody else holds the lock.
    """
    path = drafts_dir / f".{draft_id}.lock"
    while True:
        lock = os.open(path, os.O_RDWR | os.O_CREAT, 0o644)
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | (0 if wait else fcntl.LOCK_NB))
            try:
                current = os.path.samestat(os.fstat(lock), path.stat())
            except FileNotFoundError:
                current = False
            if current:
                try:
                    yield
                finally:
                    path.unlink(missing_ok=True)
                return
        finally:
            os.close(lock)


def _numbered_name(name: str, number: int) -> str:
    """*name* as a file name the store accepts; from 2 on it carries *number*."""
    name = name.replace("\\", "/").rsplit("/", 1)[-1].replace("\0", "")
    name = name.encode("utf-8", "ignore").decode()
    if name in ("", ".", ".."):
        name = "attachment"
    stem, dot, extension = name.rpartition(".")
    if not stem or len(extension.encode()) > 16:
        stem, dot, extension = name, "", ""
    tail = (f"-{number}" if number > 1 else "") + dot + extension
    room = _MAX_FILENAME_BYTES - len(tail.encode())
    return stem.encode()[:room].decode(errors="ignore") + tail


def _name_key(name: str) -> str:
    """Equal for two names that some filesystem would take for one file."""
    return unicodedata.normalize("NFC", name).casefold()


def stage_draft_files(
    draft_id: str,
    files: Iterable[tuple[str, bytes]],
    *,
    drafts_dir: Path | None = None,
    existing: Iterable[str] = (),
) -> list[str]:
    """Copy files into the draft's own directory, all of them or none.

    The compose sheet asks for a draft's files by name, so every copy gets a name
    that is unique within the draft: a second ``shot.png`` becomes ``shot-2.png``.

    Args:
        draft_id: The draft, which need not be written yet.
        files: The name and content of each file. Only the last part of a name counts.
        drafts_dir: The draft store; this process's own when not given.
        existing: The ``attachment_paths`` the draft already has.

    Returns:
        The absolute paths of the copies, in order, for ``attachment_paths``.

    Raises:
        ValueError: ``draft_id`` is not a draft id.
        OSError: A file could not be written.
    """
    if not is_draft_id(draft_id):
        raise ValueError("Invalid draft id")
    directory = _files_dir((drafts_dir or _drafts_dir()).resolve(), draft_id)
    directory.mkdir(parents=True, exist_ok=True)
    taken = {_name_key(Path(path).name) for path in existing}
    taken.update(_name_key(path.name) for path in directory.iterdir())
    staged: list[str] = []
    try:
        for name, data in files:
            number = 1
            while _name_key(candidate := _numbered_name(name, number)) in taken:
                number += 1
            taken.add(_name_key(candidate))
            path = directory / candidate
            staged.append(str(path))
            path.write_bytes(data)
    except OSError:
        _unlink_all(staged)
        raise
    return staged


def _unlink_all(paths: Iterable[str]) -> None:
    for path in paths:
        Path(path).unlink(missing_ok=True)


def _is_expired(path: Path, now: float) -> bool:
    try:
        return now - path.stat().st_mtime > DRAFT_TTL_SECONDS
    except FileNotFoundError:
        return False


def _cleanup_expired_drafts(drafts_dir: Path | None = None) -> None:
    """Delete drafts older than DRAFT_TTL_SECONDS with their sidecars and copied files.

    A sidecar and a directory of copied files follow their draft; one with no
    draft expires on its own mtime, and so does a write's temporary file or a lock
    file left behind by a crash (a younger one may be a write in flight). A draft
    that is being changed right now is left for the next sweep. Files whose name
    does not follow the draft-id contract are left alone.
    """
    drafts_dir = drafts_dir or _drafts_dir()
    if not drafts_dir.exists():
        return
    now = time.time()
    for path in drafts_dir.glob("draft-*.json"):
        stem = path.stem
        if is_draft_id(stem):
            if _is_expired(path, now):
                try:
                    with _draft_lock(drafts_dir, stem, wait=False):
                        if _is_expired(path, now):
                            _remove_draft(drafts_dir, stem)
                except BlockingIOError:
                    continue
        elif stem.endswith(SIDECAR_SUFFIX) and is_draft_id(stem[: -len(SIDECAR_SUFFIX)]):
            draft_path, _ = _draft_paths(drafts_dir, stem[: -len(SIDECAR_SUFFIX)])
            if not draft_path.exists() and _is_expired(path, now):
                path.unlink(missing_ok=True)
    for path in drafts_dir.glob("draft-*"):
        if is_draft_id(path.name) and path.is_dir():
            draft_path, _ = _draft_paths(drafts_dir, path.name)
            if not draft_path.exists() and _is_expired(path, now):
                _remove_files(drafts_dir, path.name)
    for path in drafts_dir.glob(".draft-*.json.*.tmp"):
        if TEMP_PATTERN.fullmatch(path.name) and _is_expired(path, now):
            path.unlink(missing_ok=True)
    for path in drafts_dir.glob(".draft-*.lock"):
        if (match := _LOCK_PATTERN.fullmatch(path.name)) and _is_expired(path, now):
            try:
                with _draft_lock(drafts_dir, match[1], wait=False):
                    pass  # letting go removes the file
            except BlockingIOError:
                continue


def _summary(path: Path) -> DraftSummary | None:
    """One list row for a draft file, or None (logged) when it is unusable."""
    try:
        mtime = path.stat().st_mtime
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        logger.warning("Skipping unreadable draft %s: %s", path.name, exc)
        return None
    if not isinstance(data, dict):
        logger.warning("Skipping draft %s: not a JSON object", path.name)
        return None
    if data.get("draft_id") != path.stem:
        logger.warning("Skipping draft %s: draft_id does not match the file name", path.name)
        return None
    metadata = data.get("metadata")
    session = metadata.get("session_metadata") if isinstance(metadata, dict) else None
    staged_by = session.get("created_via") if isinstance(session, dict) else None
    attachments = data.get("attachment_paths")

    def text(key: str) -> str | None:
        value = data.get(key)
        return value if isinstance(value, str) else None

    return DraftSummary(
        draft_id=path.stem,
        subject=text("subject"),
        author=text("author"),
        logbook=text("logbook"),
        created_at=datetime.fromtimestamp(mtime, tz=UTC).isoformat(),
        staged_by=staged_by if isinstance(staged_by, str) else None,
        attachment_count=len(attachments) if isinstance(attachments, list) else 0,
    )


def generate_draft_id() -> str:
    """Generate a unique draft ID."""
    return f"draft-{uuid.uuid4().hex[:12]}"


def write_draft(draft_id: str, data: dict[str, Any], drafts_dir: Path | None = None) -> Path:
    """Write a draft JSON file to the drafts directory, whole or not at all."""
    drafts_dir = drafts_dir or _ensure_drafts_dir()
    filepath = drafts_dir / f"{draft_id}.json"
    atomic_write_json(filepath, data)
    return filepath


def read_draft(draft_id: str, drafts_dir: Path | None = None) -> dict[str, Any] | None:
    """Read a draft JSON file. Returns None if not found.

    Raises :class:`DraftCorrupt` when the file is not UTF-8 JSON, not an
    object, or not a draft's shape (``DraftResponse``).
    """
    filepath = (drafts_dir or _drafts_dir()) / f"{draft_id}.json"
    try:
        text = filepath.read_text(encoding="utf-8")
    except FileNotFoundError:
        return None
    except UnicodeDecodeError as exc:
        raise DraftCorrupt(draft_id, "not UTF-8") from exc
    try:
        data = json.loads(text)
    except ValueError as exc:
        raise DraftCorrupt(draft_id, "not valid JSON") from exc
    if not isinstance(data, dict):
        raise DraftCorrupt(draft_id, "not a JSON object")
    try:
        DraftResponse.model_validate(data)
    except ValidationError as exc:
        fields = ", ".join(".".join(str(p) for p in err["loc"]) for err in exc.errors())
        raise DraftCorrupt(draft_id, f"wrong shape ({fields})") from exc
    return data


def _read_draft_or_http(draft_id: str) -> dict[str, Any]:
    """``read_draft`` for a route: 404 when missing, 422 when corrupt."""
    try:
        data = read_draft(draft_id)
    except DraftCorrupt as exc:
        logger.warning("%s", exc)
        raise HTTPException(status_code=422, detail=str(exc)) from None
    if data is None:
        raise HTTPException(status_code=404, detail=f"Draft {draft_id} not found")
    return data


class DraftRefusal(Exception):
    """A refusal to create a draft or add to one, with the code a client acts on."""

    def __init__(self, status: int, code: str, detail: str) -> None:
        super().__init__(detail)
        self.status = status
        self.code = code
        self.detail = detail

    def response(self) -> JSONResponse:
        return JSONResponse(
            status_code=self.status, content={"detail": self.detail, "code": self.code}
        )


def _caller(request: Request) -> str | None:
    """The account the app's gate admitted this request for, or None for nobody."""
    return owner_from_header(getattr(request.state, OWNER_STATE_KEY, None))


def _records_among(contents: Iterable[bytes]) -> list[ScreenRecord]:
    """Every screen and tool record among some files. Slow: use a thread."""
    return [record for data in contents for record in records_in(data)]


def _records_on_disk(paths: Sequence[str]) -> list[ScreenRecord]:
    contents = []
    for path in paths:
        try:
            contents.append(Path(path).read_bytes())
        except OSError:
            continue  # a file that is gone brings no record to the entry either
    return _records_among(contents)


def _check_records_fit(records: Sequence[ScreenRecord]) -> None:
    """Refuse more records than one entry can store, before anything is written."""
    if not records:
        return
    try:
        write_record_list(records)
    except ValueError as exc:
        raise DraftRefusal(409, "too_many", str(exc)) from None


async def _read_form_files(form: DraftFilesForm) -> list[tuple[str, bytes]]:
    """The form's files as name and content, each offered record checked."""
    files: list[tuple[str, bytes]] = []
    for upload, is_record in [(f, False) for f in form.files] + [(f, True) for f in form.records]:
        name = upload.filename or ""
        if not name and not is_record:
            continue  # a browser's empty file input
        data = await upload.read()
        try:
            validate_file_size(len(data), name)
        except AttachmentValidationError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if is_record and await asyncio.to_thread(parse_record, data) is None:
            raise DraftRefusal(
                422, "invalid_record", f"'{name}' is not a valid screen or tool record"
            )
        files.append((name, data))
    return files


def _callers_draft(
    draft_id: str, caller: str | None, drafts_dir: Path | None = None
) -> dict[str, Any]:
    """The caller's draft; one that is gone and one of somebody else read the same."""
    draft = read_draft(draft_id, drafts_dir)
    if draft is None or draft.get(OWNER_KEY) != caller:
        raise DraftRefusal(404, "draft_gone", f"Draft {draft_id} not found")
    return draft


def open_draft(caller: str | None, *, drafts_dir: Path | None = None) -> str | None:
    """The id of the caller's open draft, or None.

    The open draft is the newest unsent one the caller made from a logged CANOPY
    screen or tool, in the viewer or through the agent.

    Args:
        caller: The account, as :func:`owner_from_header` gives it.
        drafts_dir: The draft store; this process's own when not given.
    """
    drafts_dir = drafts_dir or _drafts_dir()
    _cleanup_expired_drafts(drafts_dir)
    newest: tuple[int, str] | None = None
    for path in drafts_dir.glob("draft-*.json"):
        if not is_draft_id(path.stem):
            continue
        try:
            written = path.stat().st_mtime_ns
            draft = read_draft(path.stem, drafts_dir)
        except (OSError, DraftCorrupt) as exc:
            logger.warning("Skipping unreadable draft %s: %s", path.name, exc)
            continue
        if draft is None or draft.get(FROM_SCREEN_KEY) is not True:
            continue
        if draft.get(OWNER_KEY) == caller and (newest is None or written > newest[0]):
            newest = (written, path.stem)
    return newest[1] if newest else None


def add_files_to_draft(
    draft_id: str,
    files: Sequence[tuple[str, bytes]],
    *,
    caller: str | None,
    drafts_dir: Path | None = None,
) -> None:
    """Add files to an unsent draft of the caller, all or none; its hour starts again.

    Nothing else of the draft changes. Slow, and it can wait for another process:
    use a thread.

    Args:
        draft_id: The draft.
        files: The name and content of each file.
        caller: The account, as :func:`owner_from_header` gives it.
        drafts_dir: The draft store; this process's own when not given.

    Raises:
        DraftRefusal: ``draft_gone`` when the draft was sent, discarded or expired, or
            is not the caller's; ``too_many`` when it would bring more records than
            one entry holds.
        DraftCorrupt: The draft file is unreadable.
        OSError: A file could not be written.
    """
    drafts_dir = drafts_dir or _drafts_dir()
    _callers_draft(draft_id, caller, drafts_dir)
    records = _records_among(data for _, data in files)
    with _draft_lock(drafts_dir, draft_id):
        draft = _callers_draft(draft_id, caller, drafts_dir)
        held = draft.get("attachment_paths") or []
        _check_records_fit(_records_on_disk(held) + records)
        added = stage_draft_files(draft_id, files, drafts_dir=drafts_dir, existing=held)
        try:
            write_draft(draft_id, {**draft, "attachment_paths": held + added}, drafts_dir)
        except OSError:
            _unlink_all(added)
            raise


# The gate matches a multipart route by its exact path, so neither route below has
# the draft id in its path.
@draft_router.post("/drafts/screen", response_model=DraftCreateResponse)
async def create_screen_draft(
    request: Request,
    form: Annotated[ScreenDraftForm, Form(media_type="multipart/form-data")],
) -> DraftCreateResponse | JSONResponse:
    """Create a draft from a logged CANOPY screen or tool, with its files.

    Refused with ``{detail, code}``: 422 ``invalid_record`` when a file in
    ``records`` is not a valid record, 409 ``too_many`` when the files
    bring more records than one entry holds.
    """
    try:
        files = await _read_form_files(form)
        records = await asyncio.to_thread(_records_among, [data for _, data in files])
        await asyncio.to_thread(_check_records_fit, records)
    except DraftRefusal as refusal:
        return refusal.response()
    draft_id = generate_draft_id()
    drafts_dir = _ensure_drafts_dir()
    try:
        paths = await asyncio.to_thread(stage_draft_files, draft_id, files, drafts_dir=drafts_dir)
        write_draft(
            draft_id,
            {
                "draft_id": draft_id,
                "subject": form.subject,
                "details": form.details,
                "author": form.author,
                "logbook": form.logbook,
                "shift": form.shift,
                "tags": [tag.strip() for tag in form.tags.split(",") if tag.strip()],
                "attachment_paths": paths,
                OWNER_KEY: _caller(request),
                FROM_SCREEN_KEY: True,
            },
        )
    except OSError:
        _remove_files(drafts_dir, draft_id)
        raise
    return DraftCreateResponse(draft_id=draft_id, message=f"Draft {draft_id} created")


@draft_router.post("/drafts/files", response_model=DraftCreateResponse)
async def add_draft_files(
    request: Request,
    form: Annotated[DraftAddFilesForm, Form(media_type="multipart/form-data")],
) -> DraftCreateResponse | JSONResponse:
    """Add files to an unsent draft of the caller, whose hour then starts again.

    Refused as on ``POST /drafts/screen``, and with 404 ``draft_gone`` when the
    draft was sent, discarded or expired, or is not the caller's.
    """
    draft_id = _require_draft_id(form.draft_id)
    caller = _caller(request)
    _cleanup_expired_drafts()
    try:
        _callers_draft(draft_id, caller)
        files = await _read_form_files(form)
        await asyncio.to_thread(add_files_to_draft, draft_id, files, caller=caller)
    except DraftRefusal as refusal:
        return refusal.response()
    except DraftCorrupt as exc:
        logger.warning("%s", exc)
        raise HTTPException(status_code=422, detail=str(exc)) from None
    return DraftCreateResponse(
        draft_id=draft_id, message=f"{len(files)} file(s) added to draft {draft_id}"
    )


@draft_router.get("/drafts/screen", response_model=ScreenDraftResponse)
async def newest_screen_draft(request: Request) -> ScreenDraftResponse:
    """Name the caller's open draft, or null."""
    return ScreenDraftResponse(draft=open_draft(_caller(request)))


@draft_router.post("/drafts", response_model=DraftCreateResponse)
async def create_draft(req: DraftCreateRequest) -> DraftCreateResponse:
    """Create a new draft entry (pre-fill data for the web form)."""
    draft_id = generate_draft_id()
    data = {
        "draft_id": draft_id,
        "subject": req.subject,
        "details": req.details,
        "author": req.author,
        "logbook": req.logbook,
        "shift": req.shift,
        "tags": req.tags or [],
    }
    write_draft(draft_id, data)
    return DraftCreateResponse(
        draft_id=draft_id,
        message=f"Draft {draft_id} created",
    )


@draft_router.get("/drafts", response_model=DraftListResponse)
async def list_drafts() -> DraftListResponse:
    """List every unexpired draft, newest first. Triggers cleanup of expired drafts."""
    _cleanup_expired_drafts()
    drafts_dir = _drafts_dir()
    if not drafts_dir.exists():
        return DraftListResponse(drafts=[])
    rows = [
        row
        for path in drafts_dir.glob("draft-*.json")
        if is_draft_id(path.stem) and (row := _summary(path)) is not None
    ]
    rows.sort(key=lambda row: row.created_at, reverse=True)
    return DraftListResponse(drafts=rows)


@draft_router.get("/drafts/{draft_id}", response_model=DraftResponse)
async def get_draft(draft_id: str) -> DraftResponse:
    """Retrieve a draft by ID. Triggers cleanup of expired drafts."""
    _require_draft_id(draft_id)
    _cleanup_expired_drafts()
    return DraftResponse.model_validate(_read_draft_or_http(draft_id))


@draft_router.get("/drafts/{draft_id}/attachments/{filename}")
async def get_draft_attachment(draft_id: str, filename: str) -> Response:
    """Serve a staged attachment file from a draft.

    Only files listed in the draft's ``attachment_paths`` are served
    (prevents path-traversal attacks).
    """
    _require_draft_id(draft_id)
    data = _read_draft_or_http(draft_id)

    attachment_paths = data.get("attachment_paths") or []
    # Find the path whose basename matches the requested filename
    matched_path: str | None = None
    for p in attachment_paths:
        if Path(p).name == filename:
            matched_path = p
            break

    if matched_path is None:
        raise HTTPException(
            status_code=404,
            detail=f"Attachment '{filename}' not found in draft {draft_id}",
        )

    file_path = Path(matched_path)
    if not file_path.exists():
        raise HTTPException(status_code=404, detail="Attachment file not found on disk")

    return attachment_response(file_path.read_bytes(), filename)


@draft_router.delete("/drafts/{draft_id}", status_code=204)
async def delete_draft(draft_id: str) -> Response:
    """Discard a draft: remove its JSON file, its sidecar and the files copied for it.

    All paths are built from the validated id; a file the draft only names,
    outside its own directory, is never removed.
    """
    _require_draft_id(draft_id)

    def remove() -> None:
        drafts_dir = _drafts_dir()
        with _draft_lock(drafts_dir, draft_id):
            _remove_draft(drafts_dir, draft_id)

    try:
        await asyncio.to_thread(remove)
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail=f"Draft {draft_id} not found") from None
    return Response(status_code=204)
