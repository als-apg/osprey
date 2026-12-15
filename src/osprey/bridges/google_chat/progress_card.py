"""The card a Chat space sees while a run is in flight.

Pure presentation: :func:`build_progress_card` turns the progress mapping the engine
hands :meth:`~osprey.bridges.google_chat.ops.GoogleChatOps.post_progress` (the worker's
facts plus a ``status``) into one ``cardsV2`` entry. No Chat call is made here and
nothing is imported from Google or from the engine.

What the card says is layered, so it never looks frozen:

* the agent's checklist, when it keeps one;
* otherwise the last line of prose it wrote;
* and, while the run is in flight, the tool it is in — which a run that neither plans
  nor writes still has.

The header carries the time since the ack and the number of steps so far.

The mapping comes from a worker over the wire, so every value is read defensively: a
missing or malformed key costs that row and never raises.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

CARD_ID = "osprey-progress"
"""The card's id within its message. One card per ack, so one constant."""

RUNNING_TITLE = "Working…"
DONE_TITLE = "Done"
STOPPED_TITLE = "Stopped"
"""The three titles. A run that did not complete is *stopped* and nothing more: whether
it is retried, queued or abandoned is what the message that follows says, and the card
never guesses at it."""

MAX_ROWS = 10
"""The most checklist rows drawn. Chat refuses an oversized card outright, and a refused
card would freeze the last one in place for the rest of the run."""

ROW_LIMIT = 140
"""The most characters of one row."""

BUSY_LABEL = "Working"
"""What the tool row says for a tool with no usable name."""

TOOL_LABELS: Mapping[str, str] = {
    "Agent": "Delegating a sub-task",
    "Bash": "Running a command",
    "Edit": "Editing a file",
    "Glob": "Looking for files",
    "Grep": "Searching files",
    "Read": "Reading a file",
    "Task": "Delegating a sub-task",
    "TodoWrite": "Planning",
    "WebFetch": "Fetching a page",
    "WebSearch": "Searching the web",
    "Write": "Writing a file",
}
"""Phrases for the agent runtime's own tools. Every other tool — each one a deployment
adds — is named by its own leaf name, read as words (see :func:`tool_label`)."""

_TODO_MARKS = {"completed": "✅", "in_progress": "⏳"}
_TODO_MARK = "▪️"
_TOOL_MARK = "⚙️"


def tool_label(name: Any) -> str:
    """A phrase for the tool ``name``; never raises.

    A tool of the agent runtime has a phrase in :data:`TOOL_LABELS`. Any other is read
    off its leaf name — ``mcp__archive__read_history`` becomes ``Read history`` — so a
    tool no one listed still reads as words.
    """
    if not isinstance(name, str) or not name:
        return BUSY_LABEL
    if name in TOOL_LABELS:
        return TOOL_LABELS[name]
    leaf = name.split("__")[-1]
    return leaf.replace("_", " ").replace("-", " ").strip().capitalize() or BUSY_LABEL


def elapsed_label(seconds: float) -> str:
    """``seconds`` as ``m:ss`` (``0:40``, ``12:05``); a negative time reads ``0:00``."""
    whole = max(0, int(seconds))
    return f"{whole // 60}:{whole % 60:02d}"


def _clip(text: str) -> str:
    """``text`` cut to :data:`ROW_LIMIT` characters, ending in an ellipsis when cut."""
    if len(text) > ROW_LIMIT:
        return text[: ROW_LIMIT - 1].rstrip() + "…"
    return text


def _row(text: str) -> dict[str, Any]:
    return {"decoratedText": {"text": text}}


def _steps(progress: Mapping[str, Any]) -> int:
    steps = progress.get("steps")
    return steps if isinstance(steps, int) and not isinstance(steps, bool) and steps > 0 else 0


def _checklist(progress: Mapping[str, Any]) -> list[str]:
    """The checklist as drawn rows; a list longer than :data:`MAX_ROWS` ends in a count
    of the rows left out."""
    todos = progress.get("todos")
    if not isinstance(todos, list):
        return []
    rows: list[str] = []
    for item in todos:
        if not isinstance(item, Mapping):
            continue
        content = item.get("content")
        if not isinstance(content, str) or not content.strip():
            continue
        status = item.get("status")
        mark = _TODO_MARKS.get(status, _TODO_MARK) if isinstance(status, str) else _TODO_MARK
        rows.append(f"{mark} {_clip(content.strip())}")
    if len(rows) > MAX_ROWS:
        left_out = len(rows) - (MAX_ROWS - 1)
        rows = [*rows[: MAX_ROWS - 1], f"{_TODO_MARK} … and {left_out} more"]
    return rows


def build_progress_card(progress: Mapping[str, Any], *, elapsed: float) -> dict[str, Any]:
    """One ``cardsV2`` entry showing ``progress`` after ``elapsed`` seconds.

    Args:
        progress: The engine's progress mapping: ``status`` (``"running"`` while the
            run is in flight, else the terminal result's status) and the worker's
            ``steps``, ``tool``, ``text`` and ``todos``, any of which may be missing.
        elapsed: Seconds since the ack.

    Returns:
        ``{"cardId", "card": {"header", "sections"}}``, always with at least one row.
    """
    status = progress.get("status")
    running = status == "running"
    title = RUNNING_TITLE if running else DONE_TITLE if status == "completed" else STOPPED_TITLE
    steps = _steps(progress)
    step_word = "step" if steps == 1 else "steps"

    rows = _checklist(progress)
    text = progress.get("text")
    if not rows and isinstance(text, str) and text.strip():
        rows = [_clip(text.strip())]
    if running:
        rows.append(f"{_TOOL_MARK} {tool_label(progress.get('tool'))}")
    if not rows:
        # A section with no widget is refused; an ended run that neither planned nor
        # wrote still gets one line.
        rows = [f"{steps} {step_word}"]

    return {
        "cardId": CARD_ID,
        "card": {
            "header": {
                "title": title,
                "subtitle": f"{elapsed_label(elapsed)} · {steps} {step_word}",
            },
            "sections": [{"widgets": [_row(row) for row in rows]}],
        },
    }
