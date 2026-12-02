"""What a run in flight is doing, for the status body of a pending run.

A module-level dict keyed by dispatch ``run_id`` holding a small digest of the run's
events: the tool it started last, the last line of prose it wrote, and its checklist
when it keeps one. The status body of a pending run repeats the digest as ``progress``
beside the step count :mod:`~osprey.mcp_server.dispatch_worker.run_stats` keeps, so a
caller that already polls the run sees it move without reading the event stream. The
stream has one reader per run; the status body has any number.

The digest holds facts, never wording: a tool is named as the model named it, and how
any of it is shown is the reader's choice. Every value is bounded here, because the
events carry raw model output with no schema.

The dispatch worker runs a single asyncio event loop; the run coroutine and the status
route are cooperatively scheduled on it, so plain dict access is race-free and needs no
lock.
"""

from __future__ import annotations

from typing import Any

#: The agent runtime's planning tool: its input is the run's whole checklist.
TODO_TOOL = "TodoWrite"

#: The most characters of one line the digest keeps (the prose line, a checklist row).
TEXT_LIMIT = 300

#: The most checklist rows the digest keeps.
MAX_TODOS = 20

_DEFAULT_TODO_STATUS = "pending"

# run_id -> {"tool": str | None, "text": str, "todos": [{"content", "status"}]}.
# Entries are created on the first event that moves the digest and removed in
# dispatch_api._run_dispatch_task's finally.
_progress: dict[str, dict[str, Any]] = {}


def note(run_id: str, event: Any) -> None:
    """Fold one of ``run_id``'s events into its digest. Never raises.

    A ``tool_start`` names the tool the run is in, and replaces the checklist when the
    tool is :data:`TODO_TOOL`; a ``text`` keeps its last line that says something.
    Every other event, and anything that is not an event, leaves the digest alone.
    """
    if not isinstance(event, dict):
        return
    kind = event.get("type")
    if kind == "tool_start":
        name = event.get("name")
        digest = _digest(run_id)
        digest["tool"] = name if isinstance(name, str) and name else None
        if name == TODO_TOOL:
            payload = event.get("input")
            todos = payload.get("todos") if isinstance(payload, dict) else None
            if isinstance(todos, list):
                digest["todos"] = _rows(todos)
    elif kind == "text":
        line = _last_line(event.get("content"))
        if line:
            _digest(run_id)["text"] = line


def snapshot(run_id: str) -> dict[str, Any] | None:
    """A copy of ``run_id``'s digest, or ``None`` while no event has moved it."""
    digest = _progress.get(run_id)
    if digest is None:
        return None
    return {**digest, "todos": [dict(row) for row in digest["todos"]]}


def pop(run_id: str) -> None:
    """Forget ``run_id``'s digest (called once the run is done)."""
    _progress.pop(run_id, None)


def _digest(run_id: str) -> dict[str, Any]:
    digest = _progress.get(run_id)
    if digest is None:
        digest = {"tool": None, "text": "", "todos": []}
        _progress[run_id] = digest
    return digest


def _clip(text: str) -> str:
    """``text`` cut to :data:`TEXT_LIMIT` characters, ending in an ellipsis when cut."""
    if len(text) > TEXT_LIMIT:
        return text[: TEXT_LIMIT - 1].rstrip() + "…"
    return text


def _last_line(text: Any) -> str:
    """The last line of ``text`` that says something, clipped; empty when none does."""
    if not isinstance(text, str):
        return ""
    for line in reversed(text.splitlines()):
        if line.strip():
            return _clip(line.strip())
    return ""


def _rows(todos: list[Any]) -> list[dict[str, str]]:
    """The checklist as plain ``content`` / ``status`` rows, empty rows dropped."""
    rows: list[dict[str, str]] = []
    for item in todos:
        if item is None:
            continue
        if isinstance(item, dict):
            text = item.get("content") or item.get("activeForm") or ""
            status = item.get("status")
        else:
            text, status = item, None
        content = _clip(str(text).strip())
        if not content:
            continue
        rows.append(
            {
                "content": content,
                "status": status if isinstance(status, str) and status else _DEFAULT_TODO_STATUS,
            }
        )
        if len(rows) == MAX_TODOS:
            break
    return rows
