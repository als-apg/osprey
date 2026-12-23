"""The chat's queued messages, kept across a restart of the agent or of this server.

A message an operator sends while the agent works waits in a queue the session
owns (:class:`~osprey.interfaces.web_terminal.operator_session.OperatorSession`).
The queue is written here on every change, so a message the agent never took in
is still there, and shown as not sent, after the agent process or this server
has been replaced.

One JSON document holds every session's queue, keyed by session key, beside the
control-context record: the directory is the operator's own agent-data root, so
one operator's queue is never in another's.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from osprey.interfaces.web_terminal._json_store import read_json_object, write_json_atomic
from osprey_connectors import posture_store

logger = logging.getLogger("osprey.interfaces.web_terminal.chat_queue_store")

__all__ = ["STORE_FILENAME", "read", "store_path", "write"]

#: The document's name, beside ``control_context.json`` in the same directory.
STORE_FILENAME = "chat-queue.json"


def store_path() -> Path | None:
    """Where the document lives, or ``None`` when it has no location."""
    try:
        directory = posture_store.state_dir()
    except Exception:  # an unresolvable root is "no file", not a crash
        logger.warning("The chat queue's location does not resolve", exc_info=True)
        return None
    return None if directory is None else directory / STORE_FILENAME


def _items(value: Any) -> list[dict[str, str]]:
    """The well-formed ``{"id", "text"}`` entries of *value*, in order."""
    if not isinstance(value, list):
        return []
    return [
        {"id": entry["id"], "text": entry["text"]}
        for entry in value
        if isinstance(entry, dict)
        and isinstance(entry.get("id"), str)
        and isinstance(entry.get("text"), str)
        and entry["id"]
    ]


def read(key: str) -> list[dict[str, str]]:
    """The messages stored for session *key*, oldest first; empty when there are none."""
    path = store_path()
    if path is None:
        return []
    return _items((read_json_object(path) or {}).get(key))


def write(key: str, items: list[dict[str, str]]) -> None:
    """Store *items* as session *key*'s queue; an empty list removes the entry.

    Best-effort: a failed write is logged and the queue stays in memory.
    """
    path = store_path()
    if path is None:
        if items:
            logger.warning(
                "This deployment's agent-data root does not resolve, so the queued "
                "messages of session %s are held in memory only.",
                key,
            )
        return
    document = read_json_object(path) or {}
    stored = _items(items)
    if not stored and key not in document:
        return
    if stored:
        document[key] = stored
    else:
        del document[key]
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        write_json_atomic(path, document)
    except OSError:
        logger.warning("Could not persist the chat queue to %s", path, exc_info=True)
