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
    "REASON_NOT_ACCEPTED",
    "REASON_NOT_RECEIVER",
    "REASON_NOT_SENDER",
    "REASON_NOT_WAITING",
    "REASON_NOTICE_NOT_ANSWERED",
    "REASON_REQUIRED",
    "REASON_UNKNOWN_KIND",
    "REFUSAL_REASONS",
    "RequestNotWritten",
    "RequestRefused",
]

#: A decline carries no reason.
REASON_REQUIRED = "reason_required"
#: The request is no longer waiting.
REASON_NOT_WAITING = "not_waiting"
#: ``live`` asked of a request that is not accepted.
REASON_NOT_ACCEPTED = "not_accepted"
#: Only a receiver (or the host) may do this.
REASON_NOT_RECEIVER = "not_receiver"
#: Only the request's sender may do this.
REASON_NOT_SENDER = "not_sender"
#: The kind is not one of :data:`osprey.requests.state.KINDS`.
REASON_UNKNOWN_KIND = "unknown_kind"
#: Accept, decline or live asked of a Notice, which is only withdrawn.
REASON_NOTICE_NOT_ANSWERED = "notice_not_answered"
#: Every reason a :class:`RequestRefused` can carry.
REFUSAL_REASONS: tuple[str, ...] = (
    REASON_REQUIRED,
    REASON_NOT_WAITING,
    REASON_NOT_ACCEPTED,
    REASON_NOT_RECEIVER,
    REASON_NOT_SENDER,
    REASON_UNKNOWN_KIND,
    REASON_NOTICE_NOT_ANSWERED,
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
