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
"""

from __future__ import annotations

import asyncio
import json
import re
import shutil
import time
import unicodedata
import uuid
from collections.abc import Iterable, Sequence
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
    parse_record_list,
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

    ``records`` are the files the caller offers as screen records: one that is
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
    """The caller's newest draft made from a screen, if there is one."""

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
#: whether it was made from a screen.
OWNER_KEY = "owner"
FROM_SCREEN_KEY = "from_screen"

#: The longest file name the usual filesystems accept.
_MAX_FILENAME_BYTES = 255

#: The temporary files ``atomic_write_json`` leaves behind only when a writer dies.
TEMP_PATTERN = re.compile(rf"\.{DRAFT_ID_PATTERN.pattern}\.json\.[^/]+\.tmp")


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


def _cleanup_expired_drafts() -> None:
    """Delete drafts older than DRAFT_TTL_SECONDS with their sidecars and copied files.

    A sidecar and a directory of copied files follow their draft; one with no
    draft expires on its own mtime, and so does a write's temporary file left
    behind by a crash (a younger one may be a write in flight). Files whose name
    does not follow the draft-id contract are left alone.
    """
    drafts_dir = _drafts_dir()
    if not drafts_dir.exists():
        return
    now = time.time()
    for path in drafts_dir.glob("draft-*.json"):
        stem = path.stem
        if is_draft_id(stem):
            if _is_expired(path, now):
                for target in _draft_paths(drafts_dir, stem):
                    target.unlink(missing_ok=True)
                _remove_files(drafts_dir, stem)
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


def write_draft(draft_id: str, data: dict[str, Any]) -> Path:
    """Write a draft JSON file to the drafts directory, whole or not at all."""
    drafts_dir = _ensure_drafts_dir()
    filepath = drafts_dir / f"{draft_id}.json"
    atomic_write_json(filepath, data)
    return filepath


def read_draft(draft_id: str) -> dict[str, Any] | None:
    """Read a draft JSON file. Returns None if not found.

    Raises :class:`DraftCorrupt` when the file is not UTF-8 JSON, not an
    object, or not a draft's shape (``DraftResponse``).
    """
    filepath = _drafts_dir() / f"{draft_id}.json"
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


class _DraftRefusal(Exception):
    """A refusal of the multipart draft routes, with the code a client acts on."""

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


def _records_in(contents: Iterable[bytes]) -> list[ScreenRecord]:
    """Every screen record among some files, single or in a list file. Slow: use a thread."""
    records: list[ScreenRecord] = []
    for data in contents:
        if (record := parse_record(data)) is not None:
            records.append(record)
        else:
            records.extend(parse_record_list(data) or [])
    return records


def _records_on_disk(paths: Sequence[str]) -> list[ScreenRecord]:
    contents = []
    for path in paths:
        try:
            contents.append(Path(path).read_bytes())
        except OSError:
            continue  # a file that is gone brings no record to the entry either
    return _records_in(contents)


def _check_records_fit(records: Sequence[ScreenRecord]) -> None:
    """Refuse more records than one entry can store, before anything is written."""
    if not records:
        return
    try:
        write_record_list(records)
    except ValueError as exc:
        raise _DraftRefusal(409, "too_many", str(exc)) from None


async def _read_form_files(
    form: DraftFilesForm,
) -> tuple[list[tuple[str, bytes]], list[ScreenRecord]]:
    """The form's files as name and content, and the screen records among them."""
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
            raise _DraftRefusal(422, "invalid_record", f"'{name}' is not a valid screen record")
        files.append((name, data))
    return files, await asyncio.to_thread(_records_in, [data for _, data in files])


def _callers_draft(draft_id: str, caller: str | None) -> dict[str, Any]:
    """The caller's draft; one that is gone and one of somebody else read the same."""
    try:
        draft = read_draft(draft_id)
    except DraftCorrupt as exc:
        logger.warning("%s", exc)
        raise HTTPException(status_code=422, detail=str(exc)) from None
    if draft is None or draft.get(OWNER_KEY) != caller:
        raise _DraftRefusal(404, "draft_gone", f"Draft {draft_id} not found")
    return draft


# The gate matches a multipart route by its exact path, so neither route below has
# the draft id in its path.
@draft_router.post("/drafts/screen", response_model=DraftCreateResponse)
async def create_screen_draft(
    request: Request,
    form: Annotated[ScreenDraftForm, Form(media_type="multipart/form-data")],
) -> DraftCreateResponse | JSONResponse:
    """Create a draft from a screen, with its files.

    Refused with ``{detail, code}``: 422 ``invalid_record`` when a file in
    ``records`` is not a valid screen record, 409 ``too_many`` when the files
    bring more records than one entry holds.
    """
    try:
        files, records = await _read_form_files(form)
        await asyncio.to_thread(_check_records_fit, records)
    except _DraftRefusal as refusal:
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
        files, records = await _read_form_files(form)
        # The draft can change or go while its files are read, so it is read again
        # after each wait. From the last read to the write nothing else runs.
        checked: list[str] | None = None
        while True:
            draft = _callers_draft(draft_id, caller)
            held = draft.get("attachment_paths") or []
            if held == checked:
                break
            present = await asyncio.to_thread(_records_on_disk, held)
            await asyncio.to_thread(_check_records_fit, present + records)
            checked = held
    except _DraftRefusal as refusal:
        return refusal.response()
    added = stage_draft_files(draft_id, files, existing=held)
    try:
        write_draft(draft_id, {**draft, "attachment_paths": held + added})
    except OSError:
        _unlink_all(added)
        raise
    return DraftCreateResponse(
        draft_id=draft_id, message=f"{len(added)} file(s) added to draft {draft_id}"
    )


@draft_router.get("/drafts/screen", response_model=ScreenDraftResponse)
async def newest_screen_draft(request: Request) -> ScreenDraftResponse:
    """Name the caller's newest unsent draft made from a screen, or null."""
    _cleanup_expired_drafts()
    caller = _caller(request)
    newest: tuple[int, str] | None = None
    for path in _drafts_dir().glob("draft-*.json"):
        if not is_draft_id(path.stem):
            continue
        try:
            written = path.stat().st_mtime_ns
            draft = read_draft(path.stem)
        except (OSError, DraftCorrupt) as exc:
            logger.warning("Skipping unreadable draft %s: %s", path.name, exc)
            continue
        if draft is None or draft.get(FROM_SCREEN_KEY) is not True:
            continue
        if draft.get(OWNER_KEY) == caller and (newest is None or written > newest[0]):
            newest = (written, path.stem)
    return ScreenDraftResponse(draft=newest[1] if newest else None)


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
    drafts_dir = _drafts_dir()
    draft_path, sidecar_path = _draft_paths(drafts_dir, draft_id)
    try:
        draft_path.unlink()
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail=f"Draft {draft_id} not found") from None
    sidecar_path.unlink(missing_ok=True)
    _remove_files(drafts_dir, draft_id)
    return Response(status_code=204)
