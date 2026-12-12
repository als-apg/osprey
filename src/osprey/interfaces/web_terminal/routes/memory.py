"""Note routes: the assistant's notebook, read and written from the page.

The notebook is the project's ``MEMORY.md``; every route names a note by its
handle and serves its text, never a file name or a path. Each note the page
writes is recorded under a writer word: the gate-minted account, else the
forwarded roster account, else the terminal's login, else this process's
identity. The raw subject a sign-in provider forwards is never a writer word,
and neither is the word reserved for the assistant's own notes.

Every add, edit and delete files one audit line naming the action, the note's
handle and the writer word; the note's text is never in the line.
"""

from __future__ import annotations

import logging

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field

from osprey.deployment.web_terminals.roster import USERNAME_CHARSET_RE
from osprey.interfaces.common_middleware import (
    HTTP_MUTATION_POSTURE,
    HTTP_MUTATION_SURFACE,
    OWNER_STATE_KEY,
    forwarded_identity,
)
from osprey.interfaces.web_terminal.claude_memory_service import (
    ClaudeMemoryService,
    MemoryValidationError,
    NoteConflictError,
)
from osprey_connectors.identity import acting_identity

logger = logging.getLogger(__name__)

router = APIRouter()

#: Audit subjects, one per kind of change to the notebook.
AUDIT_SUBJECT_NOTE_ADD = "note_add"
AUDIT_SUBJECT_NOTE_EDIT = "note_edit"
AUDIT_SUBJECT_NOTE_DELETE = "note_delete"

#: The writer word of notes the assistant saves; never a person's.
ASSISTANT_WRITER = "assistant"


class NoteBody(BaseModel):
    """Body of ``POST /api/claude-memory`` and ``PUT /api/claude-memory/{handle}``."""

    text: str = Field(description="The note's text.")


def _memory_service(request: Request) -> ClaudeMemoryService:
    return ClaudeMemoryService(request.app.state.project_cwd)


def _person_word(value: object) -> str | None:
    """*value* when it is a roster-shaped word other than the assistant's, else ``None``."""
    if not isinstance(value, str) or value == ASSISTANT_WRITER:
        return None
    return value if USERNAME_CHARSET_RE.match(value) else None


def _writer(request: Request) -> str:
    """The word a note written by this request is recorded under."""
    forwarded = forwarded_identity(request.headers)
    for candidate in (
        getattr(request.state, OWNER_STATE_KEY, None),
        forwarded.account,
        getattr(request.app.state, "terminal_user", None),
    ):
        word = _person_word(candidate)
        if word is not None:
            return word
    identity = acting_identity()
    return identity if identity != ASSISTANT_WRITER else "unknown"


def _record(request: Request, subject: str, decision: str, detail: str) -> None:
    """File the change's audit line under its subject and claim the decision. Never raises."""
    try:
        forwarded = forwarded_identity(request.headers)
        if forwarded.account is not None:
            detail = f"{detail} account={forwarded.account}"
        from osprey.audit.dedup import record_and_mark
        from osprey.audit.envelope import POSTURE_SOURCE_APP

        record_and_mark(
            decision=decision,
            reason=subject,
            surface=HTTP_MUTATION_SURFACE,
            posture=HTTP_MUTATION_POSTURE,
            posture_source=POSTURE_SOURCE_APP,
            session=None,
            subject=subject,
            detail=detail,
            role=forwarded.role,
        )
    except Exception:  # the audit trail degrades; the note does not
        logger.warning("Could not record a note change for audit", exc_info=True)


def _allowed(request: Request, subject: str, handle: str, writer: str, extra: str = "") -> None:
    from osprey.audit.envelope import DECISION_ALLOWED

    detail = f"handle={handle} writer={writer}{extra}"
    _record(request, subject, DECISION_ALLOWED, detail)


def _refused(request: Request, subject: str, handle: str, writer: str, status: int) -> None:
    from osprey.audit.envelope import DECISION_REFUSED

    _record(
        request,
        subject,
        DECISION_REFUSED,
        f"handle={_safe_handle(handle)} writer={writer} status={status}",
    )


def _safe_handle(handle: str) -> str:
    """*handle* as an audit identifier; a value that is not one is not recorded."""
    if handle and len(handle) <= 128 and all(c.isalnum() or c in ":-_" for c in handle):
        return handle
    return "<unsafe>"


@router.get("/api/claude-memory")
async def list_notes(request: Request):
    """The notebook: every note, its writer, and whether it is past the load limit."""
    return _memory_service(request).list_notes()


@router.post("/api/claude-memory")
async def add_note(body: NoteBody, request: Request):
    """Add a note to the notebook."""
    writer = _writer(request)
    try:
        item = _memory_service(request).add_note(body.text, writer)
    except MemoryValidationError as e:
        _refused(request, AUDIT_SUBJECT_NOTE_ADD, "new", writer, 422)
        raise HTTPException(status_code=422, detail=str(e)) from e
    _allowed(request, AUDIT_SUBJECT_NOTE_ADD, item["handle"], writer)
    return item


@router.put("/api/claude-memory/{handle}")
async def edit_note(handle: str, body: NoteBody, request: Request):
    """Replace a note's text; the answer carries the note's new handle."""
    writer = _writer(request)
    try:
        item = _memory_service(request).edit_note(handle, body.text, writer)
    except NoteConflictError as e:
        _refused(request, AUDIT_SUBJECT_NOTE_EDIT, handle, writer, 409)
        raise HTTPException(status_code=409, detail=str(e)) from e
    except MemoryValidationError as e:
        _refused(request, AUDIT_SUBJECT_NOTE_EDIT, handle, writer, 422)
        raise HTTPException(status_code=422, detail=str(e)) from e
    _allowed(request, AUDIT_SUBJECT_NOTE_EDIT, item["handle"], writer, f" was={handle}")
    return item


@router.delete("/api/claude-memory/{handle}")
async def delete_note(handle: str, request: Request):
    """Delete a note; a read-when-relevant note goes with its index line."""
    writer = _writer(request)
    try:
        result = _memory_service(request).delete_note(handle)
    except NoteConflictError as e:
        _refused(request, AUDIT_SUBJECT_NOTE_DELETE, handle, writer, 409)
        raise HTTPException(status_code=409, detail=str(e)) from e
    except MemoryValidationError as e:
        _refused(request, AUDIT_SUBJECT_NOTE_DELETE, handle, writer, 422)
        raise HTTPException(status_code=422, detail=str(e)) from e
    _allowed(request, AUDIT_SUBJECT_NOTE_DELETE, handle, writer)
    return result
