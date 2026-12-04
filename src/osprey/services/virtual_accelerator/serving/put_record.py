"""The put record: every Channel Access put the server received, in arrival order.

**Scope.** Channel Access puts only. A put that arrives over PVAccess does not
pass the driver and is not recorded; the header of every record says so.

A client is told "success" for a put the server refused, so the client's own
list cannot tell a put that landed from one that did not. This record is taken
on the server, at the entry of the driver's ``write``: before the put is
refused, clamped or queued. It holds a refused put as a refusal, never as a
put that was sent on.

**The address** of a put is the record, as the driver sees it: a put sent to
``X.VAL`` is recorded under ``X``. The name the client sent is not recorded.

**Off by default.** The record is switched on where the server is started, by
naming the file it is appended to. With no file named nothing is recorded and
the server behaves and prints exactly as it does without this module.

**The file** is JSON lines, appended one ``os.write`` per line, so a reader may
take it while the server runs. Its lines are of three kinds:

* a **header**, written once each time a server starts on the file:
  ``{"record": "puts", "version": 1, "marker": <address or null>, "scope": ...,
  "absent": [...]}``. ``scope`` states which puts the record holds and which
  it does not. ``absent`` names what a put carries on the wire that this
  record cannot hold, the request type and the wait kind: the driver's
  ``write(reason, value)`` is given neither;
* a **received** line, written when the put arrives: ``seq`` (the arrival
  number, from 1), ``address``, ``received`` (the value as the driver got it),
  ``native_type`` (the type and element count the channel is served with) and
  ``marker`` (the marker state, below);
* a **closed** line, written when the put's verdict is known: ``seq``,
  ``verdict`` (``accepted`` or ``refused``), ``offered`` (the value the driver
  handed to the model, after a clamp or a label look-up; ``null`` when the
  driver handed nothing on), ``applied`` (the value in force after an
  accepted put; always ``null`` for a refused one, whoever refused it) and
  ``cause`` (why it was refused, else ``null``). A value under ``offered``
  alone was offered to the model and did not land.

A put is opened on arrival and closed at its verdict because the two are
apart in time: a model's refusal, a limit's included, is known only when the
put's pass has run. A put the driver itself refuses is closed at once, so its
closed line may precede that of an earlier put still waiting for its pass. The
arrival order is the order of the received lines, and ``seq`` restates it. A
received line with no closed line is a put the server took and never finished.

**Values** are written so that no bit is lost: a float as the sixteen hex
digits of its IEEE 754 double (``bits``), a text as the hex of its UTF-8 bytes
(``bytes``), an array as every one of its elements (``items``).

**The marker.** One address may be named as the marker. A put to it is
recorded as any other put is, so it lands between the puts around it, and its
text becomes the marker state every later line carries until the next one.

Nothing here touches a model: a rebuild of the models neither clears the
record nor reorders it.
"""

from __future__ import annotations

import json
import logging
import os
import struct
import threading
import time
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

LOG = logging.getLogger(__name__)

#: The schema version of the file.
VERSION = 1

#: The verdict of a put the model took.
ACCEPTED = "accepted"
#: The verdict of a put the driver or the model refused.
REFUSED = "refused"

#: The cause of a put to a name the driver serves no variable for.
UNKNOWN_NAME = "unknown name"
#: The cause of a put to a channel that is not writable.
READ_ONLY = "read-only"
#: The cause of an enumerated put whose index names no state.
INDEX_OUT_OF_RANGE = "index out of range"
#: The cause of a refusal the driver made that is none of the above.
REFUSED_BY_DRIVER = "refused by the driver"

#: Which puts a record holds, written into its header.
SCOPE = "Channel Access puts only; a PVAccess put is not recorded"

#: What a put carries on the wire that the driver's ``write`` is not given.
ABSENT = ("request type", "wait kind")

_FILE_MODE = 0o644


def encode_value(value: object) -> dict[str, Any]:
    """``value`` as the record writes it, with every bit, byte and element kept.

    Args:
        value: A value as the driver's ``write`` receives it or hands it on.

    Returns:
        ``{"type": "float", "bits": ...}`` for a float, ``{"type": "int",
        "value": ...}`` for an integer, ``{"type": "bool", "value": ...}``,
        ``{"type": "text", "bytes": ...}`` for a string, ``{"type": "array",
        "items": [...]}`` for a list, a tuple or an array, each element
        encoded the same way, and ``{"type": "other", "text": ...}`` for
        anything else.
    """
    to_list = getattr(value, "tolist", None)
    if callable(to_list) and not isinstance(value, (str, bytes, bytearray)):
        value = to_list()
    if isinstance(value, bool):
        return {"type": "bool", "value": value}
    if isinstance(value, int):
        return {"type": "int", "value": value}
    if isinstance(value, float):
        return {"type": "float", "bits": struct.pack(">d", value).hex()}
    if isinstance(value, str):
        return {"type": "text", "bytes": value.encode("utf-8", "surrogateescape").hex()}
    if isinstance(value, (bytes, bytearray)):
        return {"type": "bytes", "bytes": bytes(value).hex()}
    if isinstance(value, (list, tuple)):
        return {"type": "array", "items": [encode_value(item) for item in value]}
    return {"type": "other", "text": repr(value)}


def decode_value(encoded: Mapping[str, Any] | None) -> object:
    """The value an :func:`encode_value` result stands for; an ``other`` as its text.

    Raises:
        ValueError: ``encoded`` is not a value this module wrote.
    """
    if encoded is None:
        return None
    kind = encoded.get("type")
    if kind in ("bool", "int"):
        return encoded["value"]
    if kind == "float":
        return float(struct.unpack(">d", bytes.fromhex(encoded["bits"]))[0])
    if kind == "text":
        return bytes.fromhex(encoded["bytes"]).decode("utf-8", "surrogateescape")
    if kind == "bytes":
        return bytes.fromhex(encoded["bytes"])
    if kind == "array":
        return [decode_value(item) for item in encoded["items"]]
    if kind == "other":
        return encoded["text"]
    raise ValueError(f"not a put record value: {encoded!r}")


class PutEntry:
    """One put of the record, from its arrival to its verdict."""

    def __init__(self, record: PutRecord, seq: int) -> None:
        self._record = record
        self.seq = seq
        self._offered: dict[str, Any] | None = None
        #: Whether the put was handed on and waits for its pass.
        self.waiting = False
        self.closed = False

    def handed_on(self, offered: object) -> None:
        """Note the value handed to the model; the verdict follows at the pass's end."""
        self._offered = encode_value(offered)
        self.waiting = True

    def close(self, verdict: str, *, cause: str | None = None, applied: object = None) -> None:
        """Write the put's verdict, once; a second close writes nothing.

        Args:
            verdict: :data:`ACCEPTED` or :data:`REFUSED`.
            cause: Why the put was refused.
            applied: The value applied, for an accepted put that was not
                handed on through :meth:`handed_on`. A refused put applied
                nothing, so its line carries ``null`` whatever is given here.
        """
        if self.closed:
            return
        self.closed = True
        encoded = None
        if verdict == ACCEPTED:
            encoded = self._offered
            if encoded is None and applied is not None:
                encoded = encode_value(applied)
        self._record._append(
            {
                "seq": self.seq,
                "event": "closed",
                "t": self._record._clock(),
                "verdict": verdict,
                "offered": self._offered,
                "applied": encoded,
                "cause": cause,
            }
        )


class PutRecord:
    """The file of one server's puts.

    Args:
        path: The file the record is appended to; created when absent. A file
            that already holds a record keeps it: this server's lines follow
            a header of their own.
        marker: The address whose puts set the marker state, or ``None``.
        clock: Returns the current instant in epoch seconds.

    Raises:
        OSError: The file cannot be opened for appending.
    """

    def __init__(
        self,
        path: Path | str,
        *,
        marker: str | None = None,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self.path = Path(path)
        self.marker = marker
        self._clock = clock
        self._lock = threading.Lock()
        self._seq = 0
        self._marker_state: str | None = None
        self._fd = os.open(self.path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, _FILE_MODE)
        self._append(
            {
                "record": "puts",
                "version": VERSION,
                "t": clock(),
                "marker": marker,
                "scope": SCOPE,
                "absent": list(ABSENT),
            }
        )

    def _append(self, line: Mapping[str, Any]) -> None:
        """Append one line; a line that cannot be written is logged, never raised.

        A put is served whether or not its line lands. A record shorter than
        the client's own list is what shows the loss.
        """
        data = (json.dumps(line, separators=(",", ":")) + "\n").encode("utf-8")
        try:
            os.write(self._fd, data)
        except OSError as exc:
            LOG.error("The put record %s could not be appended to: %s", self.path, exc)

    def received(
        self, address: str, value: object, native_type: Mapping[str, Any] | None = None
    ) -> PutEntry:
        """Record a put on its arrival; the entry its verdict is written through.

        The arrival number is taken and the line written under one lock, so
        the lines of two clients stand in the order their puts arrived.
        """
        with self._lock:
            self._seq += 1
            entry = PutEntry(self, self._seq)
            if self.marker is not None and address == self.marker:
                self._marker_state = value if isinstance(value, str) else repr(value)
            self._append(
                {
                    "seq": entry.seq,
                    "event": "received",
                    "t": self._clock(),
                    "address": address,
                    "received": encode_value(value),
                    "native_type": dict(native_type) if native_type is not None else None,
                    "marker": self._marker_state,
                }
            )
        return entry

    def close(self) -> None:
        """Close the file."""
        os.close(self._fd)


class PutRecorder:
    """Ties a :class:`PutRecord` to a driver's ``write`` and a runner's enqueue.

    The driver's ``write`` hands a put on by enqueueing it, with the value it
    applied and the callback the put's pass completes. :meth:`write` opens the
    entry around the driver's own ``write``; :meth:`enqueue`, called by the
    runner for every item it queues, finds the entry open on the same thread,
    takes the value handed on and wraps the callback so the pass's verdict
    closes the entry. An item another thread queues meanwhile is left alone.
    """

    def __init__(self, record: PutRecord) -> None:
        self.record = record
        self._open = threading.local()

    def write(
        self,
        reason: str,
        value: object,
        *,
        write: Callable[[str, Any], Any],
        native_type: Mapping[str, Any] | None,
        cause: Callable[[str, Any], str],
    ) -> Any:
        """Record the put ``(reason, value)`` around ``write``; what ``write`` returned.

        Args:
            reason: The name the driver was called with.
            value: The value the driver was called with.
            write: The driver's own ``write``.
            native_type: The type and element count ``reason`` is served with.
            cause: Names why ``write`` refused ``(reason, value)``; called
                only when it returned ``False``.

        Raises:
            BaseException: What ``write`` raised, after the put is closed as
                refused with the error as its cause.
        """
        entry = self.record.received(reason, value, native_type)
        self._open.entry = entry
        try:
            accepted = write(reason, value)
        except BaseException as exc:
            entry.close(REFUSED, cause=f"{type(exc).__name__}: {exc}")
            raise
        finally:
            self._open.entry = None
        if accepted is False:
            entry.close(REFUSED, cause=cause(reason, value))
        elif not entry.waiting:
            # Taken with nothing for the model: the driver applied it itself.
            entry.close(ACCEPTED, applied=value)
        return accepted

    def enqueue(
        self,
        values: Mapping[str, Any],
        done: Callable[[str | None], None] | None,
    ) -> Callable[[str | None], None] | None:
        """The completion callback to queue ``values`` with.

        Returns:
            ``done`` itself unless the calling thread is inside
            :meth:`write` and ``values`` carries the put: then a callback that
            closes the entry with the pass's verdict and calls ``done``.
        """
        entry: PutEntry | None = getattr(self._open, "entry", None)
        if entry is None or not values or entry.waiting:
            return done
        offered = [item["value"] if isinstance(item, Mapping) else item for item in values.values()]
        entry.handed_on(offered[0] if len(offered) == 1 else offered)

        def complete(error: str | None) -> None:
            # Closed before the client's put completes, so a reader that waits
            # for the put finds its verdict in the file.
            if error is None:
                entry.close(ACCEPTED)
            else:
                entry.close(REFUSED, cause=error)
            if done is not None:
                done(error)

        return complete


def read_put_record(path: Path | str) -> list[dict[str, Any]]:
    """The puts of a record file, in arrival order.

    Each put is its received line with ``verdict``, ``offered``, ``applied`` and
    ``cause`` from its closed line, all ``None`` for a put never closed, and ``run``,
    the count of headers read before it (a file a server was started on twice
    holds two runs, each numbering its puts from 1).

    Raises:
        ValueError: A line is not JSON, or a closed line names no received put.
    """
    puts: list[dict[str, Any]] = []
    by_seq: dict[tuple[int, int], dict[str, Any]] = {}
    run = 0
    with Path(path).open(encoding="utf-8") as handle:
        for number, text in enumerate(handle, start=1):
            if not text.strip():
                continue
            try:
                line = json.loads(text)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}, line {number}: not JSON: {exc}") from exc
            if "record" in line:
                run += 1
                continue
            key = (run, int(line["seq"]))
            if line["event"] == "received":
                put = {
                    key_: line.get(key_)
                    for key_ in ("seq", "t", "address", "received", "native_type", "marker")
                }
                put.update(
                    {"run": run, "verdict": None, "offered": None, "applied": None, "cause": None}
                )
                puts.append(put)
                by_seq[key] = put
            else:
                if key not in by_seq:
                    raise ValueError(f"{path}, line {number}: put {key[1]} closed, never received")
                by_seq[key].update(
                    {name: line.get(name) for name in ("verdict", "offered", "applied", "cause")}
                )
    return puts


__all__ = [
    "ABSENT",
    "ACCEPTED",
    "INDEX_OUT_OF_RANGE",
    "READ_ONLY",
    "REFUSED",
    "REFUSED_BY_DRIVER",
    "SCOPE",
    "UNKNOWN_NAME",
    "PutEntry",
    "PutRecord",
    "PutRecorder",
    "decode_value",
    "encode_value",
    "read_put_record",
]
