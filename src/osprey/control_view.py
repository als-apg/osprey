"""Which version of the control-context record a person was looking at.

A page, a card and a command-line review show facts of one login's record, and
the person acts on them later. Every write of the record, a stop included, gives
its file a new signature. A surface sends back the signature it was read with,
as an opaque ``view_id``, and a turn-on or an approval counts only when that is
still the record on disk. A stop needs no ``view_id``: it is never compared.

The connectors take the record lock themselves, so the comparison here and the
write it allows are two holds of it, and a stop can land between the two. Each
caller looks again after its write and takes the write back: an approval at the
record (:func:`osprey.write_authorization.approve_on_view`), a turn-on, which
changes the record itself, at the stops of its own terminal.
"""

from __future__ import annotations

from pathlib import Path

from osprey_connectors import control_context

__all__ = ["epoch_if_current", "open_view", "view_id"]


def view_id(record_file: Path | None = None) -> str | None:
    """The name of the record as it is on disk now, or ``None`` with no file.

    Read it BEFORE the facts a surface shows: a write in between then makes the
    view old rather than current. *record_file* defaults to this process's own.
    """
    signature = control_context.file_signature(record_file or control_context.record_path())
    return None if signature is None else "-".join(f"{part:x}" for part in signature)


def epoch_if_current(seen: str | None, target: str, record_file: Path | None = None) -> int | None:
    """The record's epoch when *seen* names the record on disk, else ``None``.

    Compared under the record lock, so a stop in progress is waited for. A
    record with no epoch, or none at all (then on *target*, every switch off),
    is given one here, which makes *seen* old: the next view of it is current.

    Raises:
        RecordUnavailable: The record is there and cannot be read.
        RuntimeError: No record path resolves, or the record stayed locked.
        OSError: The record could not be written.
    """
    path = record_file or control_context.record_path()
    if path is None:
        raise RuntimeError("No agent-data root: there is no control-context record to compare")
    with control_context.held_epoch(path, target) as epoch:
        return epoch if seen is not None and seen == view_id(path) else None


def open_view(target: str, record_file: Path | None = None) -> str | None:
    """:func:`view_id` for a surface that may write: a missing record is created first.

    Raises:
        As :func:`epoch_if_current`.
    """
    epoch_if_current(None, target, record_file)
    return view_id(record_file)
