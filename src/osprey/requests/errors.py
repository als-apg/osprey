"""Why :mod:`osprey.requests.filing` did not write an entry.

**RequestRefused.** The caller asked for something the request rules do not
allow, judged against the request as the caller last read it. ``reason`` is one
of :data:`REFUSAL_REASONS`, a stable word a route turns into its answer. The
fold is what enforces the rules (D2); a refusal here only answers early.

**RequestNotWritten.** The rules allowed the event but the spool writer did not
store it: the record is switched off, or the write failed. The writer has
already logged and recorded the failure; the caller must not report a send.
"""

from __future__ import annotations

__all__ = [
    "REASON_ALREADY_WRITES",
    "REASON_CHECKABLE",
    "REASON_CLOSED",
    "REASON_HAS_ISSUE",
    "REASON_NOTE_REQUIRED",
    "REASON_NOTICE_NOT_ANSWERED",
    "REASON_NOT_CHECKABLE",
    "REASON_NOT_RECEIVER",
    "REASON_NOT_SENDER",
    "REASON_REQUIRED",
    "REASON_UNKNOWN_KIND",
    "REFUSAL_REASONS",
    "RequestNotWritten",
    "RequestRefused",
]

#: A decline carries no reason.
REASON_REQUIRED = "reason_required"
#: A close carries no note.
REASON_NOTE_REQUIRED = "note_required"
#: The thread is closed; a closed thread takes no further answer.
REASON_CLOSED = "closed"
#: Decline asked of a thread nothing checks; a receiver closes it with a note.
REASON_NOT_CHECKABLE = "not_checkable"
#: Close asked of a thread a start or the host review closes; a receiver declines it.
REASON_CHECKABLE = "checkable"
#: An issue asked of a thread that already has a live one.
REASON_HAS_ISSUE = "has_issue"
#: Only a receiver (or the host) may do this.
REASON_NOT_RECEIVER = "not_receiver"
#: Only the request's sender may do this.
REASON_NOT_SENDER = "not_sender"
#: The kind is not one of :data:`osprey.requests.state.KINDS`.
REASON_UNKNOWN_KIND = "unknown_kind"
#: A reply, decline, close or issue asked of a Notice, which is only withdrawn.
REASON_NOTICE_NOT_ANSWERED = "notice_not_answered"
#: Write access asked for a login whose roster tier already writes.
REASON_ALREADY_WRITES = "already_writes"
#: Every reason a :class:`RequestRefused` can carry.
REFUSAL_REASONS: tuple[str, ...] = (
    REASON_REQUIRED,
    REASON_NOTE_REQUIRED,
    REASON_CLOSED,
    REASON_NOT_CHECKABLE,
    REASON_CHECKABLE,
    REASON_HAS_ISSUE,
    REASON_NOT_RECEIVER,
    REASON_NOT_SENDER,
    REASON_UNKNOWN_KIND,
    REASON_NOTICE_NOT_ANSWERED,
    REASON_ALREADY_WRITES,
)


class RequestRefused(Exception):
    """A request rule refused the event; nothing was written."""

    def __init__(self, reason: str, detail: str = "") -> None:
        if reason not in REFUSAL_REASONS:
            raise ValueError(
                f"unknown refusal reason {reason!r}; the reasons are {REFUSAL_REASONS}"
            )
        self.reason = reason
        self.detail = detail
        super().__init__(f"{reason}: {detail}" if detail else reason)


class RequestNotWritten(Exception):
    """The spool writer did not store the entry (record off, or a failed write)."""
