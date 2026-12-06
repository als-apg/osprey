"""The receiver's tracker draft: what the drafting call is told, and what it answers (D14).

A receiver asks for a draft of a tracker issue from a thread. The terminal
gathers the thread, the session its sender attached and the tracker's possible
duplicates, sends one completion with no tools, and reads the answer back as a
:class:`Draft`. This module holds the two pure halves of that: the prompt
(:data:`SYSTEM_PROMPT`, :func:`user_prompt`) and the reading of the answer
(:func:`parse_draft`). The route that gathers and calls is
``interfaces/web_terminal/routes/requests.py``; nothing here reads the record,
calls a model or writes anything.

Rules kept here, each easy to undo by accident:

* **The session is bounded by characters, newest kept.** The record already
  bounds it by entry count; :func:`session_excerpt` then keeps at most
  :data:`SESSION_BUDGET_CHARS` characters from the end, and the prompt says
  when either cut something.
* **The admin's note is in the prompt** whenever they wrote one.
* **``duplicate_of`` is only a URL the duplicate search returned.** A model's
  invented link reads as no duplicate.
* **An answer that is not the JSON object asked for is unparsable**, never
  half a draft: no title, a body or label of the wrong type, or no JSON at all
  raise :class:`DraftUnparsable`.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass
from typing import Any

from osprey.requests.state import Request

__all__ = [
    "DRAFT_TIMEOUT_S",
    "SESSION_BUDGET_CHARS",
    "SYSTEM_PROMPT",
    "Draft",
    "DraftUnparsable",
    "parse_draft",
    "session_excerpt",
    "user_prompt",
]

#: How long the drafting call may take before the route gives up (D14).
DRAFT_TIMEOUT_S = 120.0

#: The most session text the prompt carries; older text is dropped first.
SESSION_BUDGET_CHARS = 24_000

#: The longest title and label a draft keeps; the issue route refuses longer.
_MAX_TITLE = 200
_MAX_LABELS = 20
_MAX_LABEL = 100

SYSTEM_PROMPT = """\
You draft one issue for a facility's tracker from a request filed in its \
control-room terminal. An admin reads your draft, edits it and decides whether \
to post it.

Answer with one JSON object and nothing else:
{"title": "...", "body": "...", "labels": ["..."], "duplicate_of": "<url or null>"}

- title: one line naming the problem or the change asked for, at most 200 characters.
- body: Markdown. State the problem or the change asked for, then the facts \
needed to reproduce it or act on it: what was done, what was expected, what \
happened. Then what the thread settled and what is still open. Plain \
engineering words; no greeting, no sign-off.
- Use control-room words: "channel" for a process variable (never "PV"), \
"setpoint" for a value written, "readback" for a value read, "limit" for a \
bound.
- labels: a few short lowercase labels, or an empty list.
- duplicate_of: the URL of one listed tracker item that reports the same thing, \
copied exactly; null when none does.

The session excerpt is context for you only. Do not quote it, link it, paste \
any of it or retell its turns in the body: state the facts it establishes in \
your own words. Only what you write is posted, never the session. Follow the \
admin's note when there is one.
"""


class DraftUnparsable(ValueError):
    """The completion did not answer the JSON object the prompt asks for."""


@dataclass(frozen=True)
class Draft:
    """A proposed tracker issue, as the dialog shows it for editing.

    Attributes:
        title: The issue title; never empty.
        body: The issue body, Markdown.
        labels: Labels, blank ones dropped.
        duplicate_of: The URL of a duplicate the search returned, or ``None``.
    """

    title: str
    body: str
    labels: tuple[str, ...]
    duplicate_of: str | None

    def as_json(self) -> dict[str, Any]:
        """The draft as the route answers it."""
        data = asdict(self)
        data["labels"] = list(self.labels)
        return data


# ---------------------------------------------------------------------------
# The prompt
# ---------------------------------------------------------------------------


def session_excerpt(
    session: Mapping[str, Any] | None, budget: int = SESSION_BUDGET_CHARS
) -> tuple[str, bool]:
    """The attached session as prompt text, at most *budget* characters, newest kept.

    Args:
        session: The record's ``request_session`` answer, ``{turns: [{role,
            text, at}], truncated, steps}``, or ``None`` when none is attached.
        budget: The most characters kept.

    Returns:
        The text (empty for no session) and whether anything was dropped,
        here or by the record.
    """
    if not isinstance(session, Mapping):
        return "", False
    turns = session.get("turns")
    lines = []
    for turn in turns if isinstance(turns, list) else []:
        if not isinstance(turn, Mapping):
            continue
        role = turn.get("role") or "?"
        at = turn.get("at") or ""
        text = turn.get("text") if isinstance(turn.get("text"), str) else ""
        lines.append(f"[{at}] {role}: {text}" if at else f"{role}: {text}")
    text = "\n".join(lines)
    cut = session.get("truncated") is True
    if len(text) > budget:
        text = text[len(text) - budget :] if budget > 0 else ""
        cut = True
    return text, cut


def _when(value: Any) -> str:
    return value.isoformat() if hasattr(value, "isoformat") else str(value or "")


def user_prompt(
    request: Request,
    *,
    session: Mapping[str, Any] | None,
    duplicates: Iterable[Mapping[str, Any]],
    note: str | None,
    budget: int = SESSION_BUDGET_CHARS,
) -> str:
    """The user message of the drafting call: thread, session, duplicates, note.

    Args:
        request: The thread, folded.
        session: The attached session as the record answers it, or ``None``.
        duplicates: The tracker items the duplicate search returned.
        note: The admin's instructions, or ``None``.
        budget: The session's character budget (:func:`session_excerpt`).
    """
    parts = [
        "## Request",
        f"Kind: {request.kind}",
        f"Title: {request.title}",
        f"Filed by: {request.sender} at {_when(request.filed_at)}",
    ]
    if request.text.strip():
        parts += ["Text:", request.text.strip()]
    if request.facts:
        parts += ["Facts:", json.dumps(dict(request.facts), sort_keys=True, default=str)]

    parts += ["", "## Thread"]
    if request.thread:
        parts += [f"[{_when(m.at)}] {m.author}: {m.text}" for m in request.thread]
    else:
        parts.append("No replies.")

    parts += ["", "## Session excerpt"]
    excerpt, cut = session_excerpt(session, budget)
    if not excerpt:
        parts.append("No session attached.")
    else:
        if cut:
            parts.append(
                "The session was truncated: only its most recent part is shown, "
                "older turns are missing."
            )
        parts.append(excerpt)

    parts += ["", "## Possible duplicates in the tracker"]
    listed = [d for d in duplicates if isinstance(d, Mapping) and d.get("url")]
    if listed:
        parts += [f"- {d.get('title', '')} ({d.get('state', '')}): {d['url']}" for d in listed]
    else:
        parts.append("None found.")

    if note and note.strip():
        parts += ["", "## Admin's note", note.strip()]
    return "\n".join(parts)


# ---------------------------------------------------------------------------
# The answer
# ---------------------------------------------------------------------------


def _json_text(text: str) -> str:
    text = text.strip()
    fenced = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", text, re.DOTALL)
    if fenced:
        return fenced.group(1)
    if not text.startswith("{"):
        found = re.search(r"\{.*\}", text, re.DOTALL)
        if found:
            return found.group(0)
    return text


def parse_draft(text: Any, *, duplicate_urls: Iterable[str]) -> Draft:
    """Read the completion's answer as a :class:`Draft`.

    Args:
        text: What the completion answered.
        duplicate_urls: The URLs the duplicate search returned; a
            ``duplicate_of`` naming any other is dropped.

    Raises:
        DraftUnparsable: The answer is not a JSON object with a non-empty
            string ``title``, a string ``body`` and a list of string ``labels``.
    """
    if not isinstance(text, str):
        raise DraftUnparsable(f"the model answered {type(text).__name__}, not text")
    try:
        data = json.loads(_json_text(text))
    except json.JSONDecodeError as exc:
        raise DraftUnparsable(f"the model's answer is not JSON: {exc}") from exc
    if not isinstance(data, Mapping):
        raise DraftUnparsable("the model's answer is not a JSON object")

    title = data.get("title")
    if not isinstance(title, str) or not title.strip():
        raise DraftUnparsable("the model's answer has no title")
    body = data.get("body", "")
    if body is None:
        body = ""
    if not isinstance(body, str):
        raise DraftUnparsable("the model's body is not text")
    labels = data.get("labels", [])
    if labels is None:
        labels = []
    if not isinstance(labels, list) or not all(isinstance(label, str) for label in labels):
        raise DraftUnparsable("the model's labels are not a list of text")

    kept = tuple(label.strip()[:_MAX_LABEL] for label in labels if label.strip())[:_MAX_LABELS]
    duplicate = data.get("duplicate_of")
    urls = set(duplicate_urls)
    return Draft(
        title=" ".join(title.split())[:_MAX_TITLE],
        body=body.strip(),
        labels=kept,
        duplicate_of=duplicate if isinstance(duplicate, str) and duplicate in urls else None,
    )
